package org.airawat.heytia;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.media.AudioAttributes;
import android.media.AudioManager;
import android.media.MediaPlayer;
import android.media.SoundPool;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity implements WakeWordAudioMonitor.Listener {
    private static final int MICROPHONE_PERMISSION_REQUEST = 1001;
    private static final int EXPORT_CLIPS_REQUEST = 1002;
    private static final int CLIPS_PER_PAGE = 10;
    private static final int BACKGROUND = Color.rgb(245, 247, 244);
    private static final int FOREGROUND = Color.rgb(29, 40, 36);
    private static final int ACCENT = Color.rgb(0, 108, 81);
    private static final int DETECTED = Color.rgb(166, 47, 35);

    private final ExecutorService initializer = Executors.newSingleThreadExecutor();
    private TextView statusView;
    private TextView scoreView;
    private TextView inferenceView;
    private TextView thresholdView;
    private TextView countView;
    private TextView logView;
    private Button startStopButton;
    private SeekBar thresholdBar;
    private TextView clipsSummaryView;
    private LinearLayout clipsContainer;
    private Button previousClipsButton;
    private Button nextClipsButton;
    private Button exportClipsButton;
    private WakeWordEngine engine;
    private WakeWordAudioMonitor monitor;
    private EvaluationLogger logger;
    private DetectionClipStore clipStore;
    private SoundPool cuePool;
    private MediaPlayer clipPlayer;
    private File clipPlaybackFile;
    private int cueSoundId;
    private volatile boolean cueLoaded;
    private volatile boolean cueLoadFailed;
    private static final boolean RECALL_EXPERIMENT = true;
    private static final String MODEL_VARIANT = "Recall V6";
    private volatile boolean listening;
    private volatile boolean initializing;
    private volatile boolean hadError;
    private volatile float threshold = 0.50f;
    private int detections;
    private int clipsPage;
    private List<DetectionClipStore.DetectionClip> savedClips = Collections.emptyList();
    private long lastUiUpdate;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        try {
            logger = new EvaluationLogger(this);
            logView.setText("Private evaluation log:\n" + logger.getDisplayPath());
        } catch (IOException error) {
            logView.setText("Evaluation logging unavailable: " + error.getMessage());
        }
        if (RECALL_EXPERIMENT) {
            initializeRecallFeatures();
        }
        statusView.setText("Ready to load the final Hey Tia model");
    }

    private void buildUi() {
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(BACKGROUND);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(24), dp(28), dp(24), dp(28));
        scroll.addView(root, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView title = text("Hey Tia — " + MODEL_VARIANT, 34, true);
        title.setTextColor(ACCENT);
        root.addView(title);

        TextView subtitle = text(
                "Offline " + MODEL_VARIANT + " test\n16 kHz • 1,280 samples • 80 ms",
                16,
                false);
        subtitle.setPadding(0, dp(4), 0, dp(24));
        root.addView(subtitle);

        statusView = text("Initializing", 19, true);
        statusView.setPadding(dp(16), dp(16), dp(16), dp(16));
        statusView.setBackgroundColor(Color.WHITE);
        root.addView(statusView, matchWidth());

        scoreView = text("Score: 0.000000", 27, true);
        scoreView.setPadding(0, dp(28), 0, dp(4));
        root.addView(scoreView);

        inferenceView = text("Inference: — ms per 80 ms frame", 15, false);
        root.addView(inferenceView);

        thresholdView = text("Threshold: 0.50", 17, true);
        thresholdView.setPadding(0, dp(26), 0, dp(6));
        root.addView(thresholdView);

        thresholdBar = new SeekBar(this);
        thresholdBar.setMax(94);
        thresholdBar.setProgress(45);
        thresholdBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                threshold = (progress + 5) / 100.0f;
                thresholdView.setText(String.format(Locale.US, "Threshold: %.2f", threshold));
                WakeWordAudioMonitor active = monitor;
                if (active != null) {
                    active.setThreshold(threshold);
                }
            }

            @Override
            public void onStartTrackingTouch(SeekBar seekBar) {
            }

            @Override
            public void onStopTrackingTouch(SeekBar seekBar) {
                log("threshold", 0.0f, "changed");
            }
        });
        root.addView(thresholdBar, matchWidth());

        startStopButton = new Button(this);
        startStopButton.setText("Start listening");
        startStopButton.setTextSize(18);
        startStopButton.setAllCaps(false);
        startStopButton.setOnClickListener(view -> toggleListening());
        LinearLayout.LayoutParams buttonParams = matchWidth();
        buttonParams.setMargins(0, dp(22), 0, dp(18));
        root.addView(startStopButton, buttonParams);

        countView = text("Detections: 0", 18, true);
        root.addView(countView);

        if (RECALL_EXPERIMENT) {
            buildDetectionReviewUi(root);
        }

        TextView note = text(
                "0.50 is the synthetic calibration starting point, not a final production "
                        + "threshold. Tune only on real development speakers; keep final test "
                        + "speakers held out.",
                14,
                false);
        note.setPadding(0, dp(18), 0, dp(18));
        root.addView(note);

        logView = text("Private evaluation log not initialized", 12, false);
        logView.setTextColor(Color.DKGRAY);
        root.addView(logView);

        setContentView(scroll);
    }

    private void buildDetectionReviewUi(LinearLayout root) {
        TextView heading = text("Saved detection audio", 21, true);
        heading.setTextColor(ACCENT);
        heading.setPadding(0, dp(26), 0, dp(8));
        root.addView(heading);

        clipsSummaryView = text("Saved clips: loading…", 15, false);
        root.addView(clipsSummaryView);

        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setPadding(0, dp(10), 0, dp(8));

        previousClipsButton = new Button(this);
        previousClipsButton.setText("Previous");
        previousClipsButton.setAllCaps(false);
        previousClipsButton.setOnClickListener(view -> {
            if (clipsPage > 0) {
                clipsPage--;
                renderClips();
            }
        });
        actions.addView(previousClipsButton, weightedButton());

        nextClipsButton = new Button(this);
        nextClipsButton.setText("Next");
        nextClipsButton.setAllCaps(false);
        nextClipsButton.setOnClickListener(view -> {
            int pages = Math.max(1, (savedClips.size() + CLIPS_PER_PAGE - 1) / CLIPS_PER_PAGE);
            if (clipsPage + 1 < pages) {
                clipsPage++;
                renderClips();
            }
        });
        actions.addView(nextClipsButton, weightedButton());
        root.addView(actions, matchWidth());

        exportClipsButton = new Button(this);
        exportClipsButton.setText("Export all WAV clips + CSV (.zip)");
        exportClipsButton.setTextSize(16);
        exportClipsButton.setAllCaps(false);
        exportClipsButton.setOnClickListener(view -> launchExport());
        root.addView(exportClipsButton, matchWidth());

        TextView privacy = text(
                "Each detection saves up to the preceding 2.56 seconds as 16 kHz mono WAV in private "
                        + "app storage. Play is normalized for comfortable review; export keeps the "
                        + "original raw microphone level. Nothing leaves the phone unless you export it.",
                13,
                false);
        privacy.setPadding(0, dp(8), 0, dp(8));
        root.addView(privacy);

        clipsContainer = new LinearLayout(this);
        clipsContainer.setOrientation(LinearLayout.VERTICAL);
        root.addView(clipsContainer, matchWidth());
    }

    private LinearLayout.LayoutParams weightedButton() {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0, dp(48), 1.0f);
        params.setMargins(dp(2), 0, dp(2), 0);
        return params;
    }

    private void initializeRecallFeatures() {
        try {
            clipStore = new DetectionClipStore(this);
            refreshSavedClips(false);
        } catch (IOException error) {
            clipsSummaryView.setText("Detection audio unavailable: " + error.getMessage());
            exportClipsButton.setEnabled(false);
        }

        int resourceId = getResources().getIdentifier(
                "detection_chord",
                "raw",
                getPackageName());
        if (resourceId == 0) {
            resourceId = getResources().getIdentifier(
                    "detection_chord",
                    "raw",
                    "org.airawat.heytia");
        }
        if (resourceId == 0) {
            cueLoadFailed = true;
            return;
        }
        AudioAttributes attributes = new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build();
        cuePool = new SoundPool.Builder()
                .setAudioAttributes(attributes)
                .setMaxStreams(1)
                .build();
        cuePool.setOnLoadCompleteListener((pool, sampleId, status) -> {
            if (sampleId != cueSoundId) {
                return;
            }
            cueLoaded = status == 0;
            cueLoadFailed = status != 0;
        });
        cueSoundId = cuePool.load(this, resourceId, 1);
        if (cueSoundId == 0) {
            cueLoadFailed = true;
        }
    }

    private void toggleListening() {
        if (listening) {
            WakeWordAudioMonitor active = monitor;
            if (active != null) {
                active.stop();
            }
            return;
        }
        if (initializing) {
            return;
        }
        if (RECALL_EXPERIMENT && !cueLoaded) {
            statusView.setTextColor(DETECTED);
            statusView.setText(cueLoadFailed
                    ? "Detection sound could not be loaded."
                    : "Detection sound is still loading. Try again in a moment.");
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(
                    new String[]{Manifest.permission.RECORD_AUDIO},
                    MICROPHONE_PERMISSION_REQUEST);
            return;
        }
        initializeAndStart();
    }

    private void initializeAndStart() {
        initializing = true;
        hadError = false;
        startStopButton.setEnabled(false);
        statusView.setTextColor(FOREGROUND);
        statusView.setText("Loading model and warming streaming state…");
        initializer.submit(() -> {
            try {
                if (engine == null) {
                    engine = new WakeWordEngine(getApplicationContext());
                }
                if (monitor == null) {
                    monitor = new WakeWordAudioMonitor(engine, this);
                }
                monitor.setThreshold(threshold);
                boolean unprocessed = supportsUnprocessedAudio();
                runOnUiThread(() -> {
                    initializing = false;
                    startStopButton.setEnabled(true);
                    monitor.start(unprocessed);
                });
            } catch (Throwable error) {
                initializing = false;
                onError(error);
            }
        });
    }

    private boolean supportsUnprocessedAudio() {
        AudioManager manager = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
        return manager != null && "true".equalsIgnoreCase(
                manager.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED));
    }

    @Override
    public void onRequestPermissionsResult(
            int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == MICROPHONE_PERMISSION_REQUEST
                && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            initializeAndStart();
        } else if (requestCode == MICROPHONE_PERMISSION_REQUEST) {
            statusView.setText("Microphone permission is required.");
        }
    }

    @Override
    public void onStarted(String audioSourceName) {
        listening = true;
        hadError = false;
        log("start", 0.0f, audioSourceName);
        runOnUiThread(() -> {
            statusView.setTextColor(ACCENT);
            statusView.setText("Listening • " + audioSourceName);
            startStopButton.setText("Stop listening");
            startStopButton.setEnabled(true);
        });
    }

    @Override
    public void onFrame(float score, double inferenceMilliseconds) {
        long now = SystemClock.elapsedRealtime();
        if (now - lastUiUpdate < 160L) {
            return;
        }
        lastUiUpdate = now;
        runOnUiThread(() -> {
            scoreView.setText(String.format(Locale.US, "Score: %.6f", score));
            inferenceView.setText(String.format(
                    Locale.US,
                    "Inference: %.2f ms per 80 ms frame",
                    inferenceMilliseconds));
            if (score < threshold) {
                statusView.setTextColor(ACCENT);
            }
        });
    }

    @Override
    public void onDetected(float score, short[] preDetectionPcm) {
        long callbackStarted = System.nanoTime();
        detections++;
        boolean cueStarted = playDetectionCue();
        long cueCallMicros = (System.nanoTime() - callbackStarted) / 1_000L;
        float detectedThreshold = threshold;
        log(
                "detected",
                score,
                "wakeword;cue=" + cueStarted
                        + ";cue_call_us=" + cueCallMicros
                        + ";clip_samples=" + preDetectionPcm.length);
        DetectionClipStore activeStore = clipStore;
        if (RECALL_EXPERIMENT && activeStore != null) {
            activeStore.save(
                    preDetectionPcm,
                    score,
                    detectedThreshold,
                    (clip, error) -> runOnUiThread(() -> {
                        if (error != null) {
                            clipsSummaryView.setText(
                                    "Detection happened, but WAV save failed: " + error.getMessage());
                            return;
                        }
                        clipsPage = 0;
                        refreshSavedClips(false);
                    }));
        }
        runOnUiThread(() -> {
            countView.setText("Detections: " + detections);
            statusView.setTextColor(DETECTED);
            statusView.setText(String.format(Locale.US, "HEY TIA • %.6f", score));
        });
    }

    private boolean playDetectionCue() {
        SoundPool active = cuePool;
        if (!RECALL_EXPERIMENT || active == null || !cueLoaded || cueSoundId == 0) {
            return false;
        }
        return active.play(cueSoundId, 1.0f, 1.0f, 1, 0, 1.0f) != 0;
    }

    private void refreshSavedClips(boolean resetPage) {
        DetectionClipStore active = clipStore;
        if (active == null) {
            return;
        }
        active.list((clips, error) -> runOnUiThread(() -> {
            if (error != null) {
                clipsSummaryView.setText("Could not read saved clips: " + error.getMessage());
                return;
            }
            savedClips = clips;
            if (resetPage) {
                clipsPage = 0;
            }
            int pages = Math.max(1, (clips.size() + CLIPS_PER_PAGE - 1) / CLIPS_PER_PAGE);
            clipsPage = Math.min(clipsPage, pages - 1);
            renderClips();
        }));
    }

    private void renderClips() {
        if (!RECALL_EXPERIMENT || clipsContainer == null) {
            return;
        }
        clipsContainer.removeAllViews();
        int total = savedClips.size();
        int pages = Math.max(1, (total + CLIPS_PER_PAGE - 1) / CLIPS_PER_PAGE);
        clipsSummaryView.setText(String.format(
                Locale.US,
                "Saved clips: %d • Page %d/%d",
                total,
                clipsPage + 1,
                pages));
        previousClipsButton.setEnabled(clipsPage > 0);
        nextClipsButton.setEnabled(clipsPage + 1 < pages);
        exportClipsButton.setEnabled(total > 0);

        if (total == 0) {
            TextView empty = text("No detection audio saved yet.", 14, false);
            empty.setPadding(0, dp(10), 0, dp(10));
            clipsContainer.addView(empty);
            return;
        }

        int start = clipsPage * CLIPS_PER_PAGE;
        int end = Math.min(total, start + CLIPS_PER_PAGE);
        SimpleDateFormat localTime = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US);
        for (int index = start; index < end; index++) {
            DetectionClipStore.DetectionClip clip = savedClips.get(index);
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(dp(12), dp(10), dp(12), dp(10));
            card.setBackgroundColor(Color.WHITE);

            String score = Float.isNaN(clip.score)
                    ? "unknown"
                    : String.format(Locale.US, "%.6f", clip.score);
            TextView details = text(
                    localTime.format(new Date(clip.capturedMillis))
                            + " • score " + score
                            + String.format(
                                    Locale.US,
                                    " • %.2f s",
                                    clip.sampleCount / (double) WakeWordEngine.SAMPLE_RATE),
                    14,
                    false);
            card.addView(details);

            LinearLayout buttons = new LinearLayout(this);
            buttons.setOrientation(LinearLayout.HORIZONTAL);
            Button play = new Button(this);
            play.setText("Play");
            play.setAllCaps(false);
            play.setOnClickListener(view -> playClip(clip));
            buttons.addView(play, weightedButton());

            Button delete = new Button(this);
            delete.setText("Delete");
            delete.setAllCaps(false);
            delete.setOnClickListener(view -> deleteClip(clip));
            buttons.addView(delete, weightedButton());
            card.addView(buttons, matchWidth());

            LinearLayout.LayoutParams cardParams = matchWidth();
            cardParams.setMargins(0, dp(4), 0, dp(4));
            clipsContainer.addView(card, cardParams);
        }
    }

    private void playClip(DetectionClipStore.DetectionClip clip) {
        if (listening) {
            statusView.setTextColor(DETECTED);
            statusView.setText("Stop listening before playing a saved wake-word clip.");
            return;
        }
        releaseClipPlayer();
        try {
            NormalizedPcm reviewAudio = readAndNormalizeForReview(clip);
            File reviewFile = new File(getCacheDir(), "hey_tia_normalized_review.wav");
            writeReviewWav(reviewFile, reviewAudio.samples);
            MediaPlayer player = new MediaPlayer();
            player.setAudioAttributes(new AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build());
            player.setDataSource(reviewFile.getAbsolutePath());
            player.setOnCompletionListener(completed -> releaseClipPlayer(completed));
            player.setOnErrorListener((failed, what, extra) -> {
                releaseClipPlayer(failed);
                statusView.setTextColor(DETECTED);
                statusView.setText("Could not play the normalized review audio.");
                return true;
            });
            player.prepare();
            clipPlaybackFile = reviewFile;
            clipPlayer = player;
            player.start();
            statusView.setTextColor(ACCENT);
            statusView.setText(String.format(
                    Locale.US,
                    "Playing saved detection audio • review gain +%.1f dB",
                    reviewAudio.gainDecibels));
        } catch (IOException | IllegalArgumentException error) {
            releaseClipPlayer();
            statusView.setTextColor(DETECTED);
            statusView.setText("Playback failed: " + error.getMessage());
        }
    }

    private static NormalizedPcm readAndNormalizeForReview(
            DetectionClipStore.DetectionClip clip) throws IOException {
        long payloadBytesLong = clip.audioFile.length() - 44L;
        if (payloadBytesLong <= 0L
                || payloadBytesLong > Integer.MAX_VALUE
                || (payloadBytesLong & 1L) != 0L) {
            throw new IOException("Saved WAV has an invalid PCM payload.");
        }
        int payloadBytes = (int) payloadBytesLong;
        byte[] header = new byte[44];
        byte[] payload = new byte[payloadBytes];
        try (BufferedInputStream input = new BufferedInputStream(
                new FileInputStream(clip.audioFile))) {
            readFully(input, header);
            if (header[0] != 'R' || header[1] != 'I' || header[2] != 'F' || header[3] != 'F'
                    || header[8] != 'W' || header[9] != 'A'
                    || header[10] != 'V' || header[11] != 'E') {
                throw new IOException("Saved audio is not a RIFF/WAVE file.");
            }
            readFully(input, payload);
        }

        short[] samples = new short[payloadBytes / 2];
        int peak = 0;
        for (int index = 0; index < samples.length; index++) {
            int low = payload[index * 2] & 0xff;
            int high = payload[index * 2 + 1];
            short sample = (short) ((high << 8) | low);
            samples[index] = sample;
            peak = Math.max(peak, Math.abs((int) sample));
        }

        // Raise quiet review playback toward -3 dBFS, capped at +20 dB. The stored WAV is untouched.
        double targetPeak = 32767.0 * Math.pow(10.0, -3.0 / 20.0);
        double gain = peak == 0 ? 1.0 : Math.max(1.0, Math.min(10.0, targetPeak / peak));
        if (gain > 1.0001) {
            for (int index = 0; index < samples.length; index++) {
                int amplified = (int) Math.round(samples[index] * gain);
                samples[index] = (short) Math.max(-32768, Math.min(32767, amplified));
            }
        }
        return new NormalizedPcm(samples, 20.0 * Math.log10(gain));
    }

    private static void readFully(BufferedInputStream input, byte[] destination) throws IOException {
        int offset = 0;
        while (offset < destination.length) {
            int read = input.read(destination, offset, destination.length - offset);
            if (read < 0) {
                throw new IOException("Saved WAV ended unexpectedly.");
            }
            offset += read;
        }
    }

    private static void writeReviewWav(File destination, short[] samples) throws IOException {
        int dataBytes = Math.multiplyExact(samples.length, 2);
        try (BufferedOutputStream output = new BufferedOutputStream(
                new FileOutputStream(destination))) {
            output.write(new byte[]{'R', 'I', 'F', 'F'});
            writeLittleInt(output, 36 + dataBytes);
            output.write(new byte[]{'W', 'A', 'V', 'E'});
            output.write(new byte[]{'f', 'm', 't', ' '});
            writeLittleInt(output, 16);
            writeLittleShort(output, 1);
            writeLittleShort(output, 1);
            writeLittleInt(output, WakeWordEngine.SAMPLE_RATE);
            writeLittleInt(output, WakeWordEngine.SAMPLE_RATE * 2);
            writeLittleShort(output, 2);
            writeLittleShort(output, 16);
            output.write(new byte[]{'d', 'a', 't', 'a'});
            writeLittleInt(output, dataBytes);
            for (short sample : samples) {
                writeLittleShort(output, sample);
            }
        }
    }

    private static void writeLittleInt(OutputStream output, int value) throws IOException {
        output.write(value & 0xff);
        output.write((value >>> 8) & 0xff);
        output.write((value >>> 16) & 0xff);
        output.write((value >>> 24) & 0xff);
    }

    private static void writeLittleShort(OutputStream output, int value) throws IOException {
        output.write(value & 0xff);
        output.write((value >>> 8) & 0xff);
    }

    private static final class NormalizedPcm {
        final short[] samples;
        final double gainDecibels;

        NormalizedPcm(short[] samples, double gainDecibels) {
            this.samples = samples;
            this.gainDecibels = gainDecibels;
        }
    }

    private void deleteClip(DetectionClipStore.DetectionClip clip) {
        releaseClipPlayer();
        DetectionClipStore active = clipStore;
        if (active == null) {
            return;
        }
        active.delete(clip, (deleted, error) -> runOnUiThread(() -> {
            if (error != null) {
                clipsSummaryView.setText("Delete failed: " + error.getMessage());
                return;
            }
            refreshSavedClips(false);
        }));
    }

    private void launchExport() {
        if (listening) {
            statusView.setTextColor(DETECTED);
            statusView.setText("Stop listening before exporting detection audio.");
            return;
        }
        Intent create = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        create.addCategory(Intent.CATEGORY_OPENABLE);
        create.setType("application/zip");
        create.putExtra(
                Intent.EXTRA_TITLE,
                "hey_tia_detections_" + System.currentTimeMillis() + ".zip");
        startActivityForResult(create, EXPORT_CLIPS_REQUEST);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != EXPORT_CLIPS_REQUEST
                || resultCode != RESULT_OK
                || data == null
                || data.getData() == null) {
            return;
        }
        Uri destination = data.getData();
        DetectionClipStore active = clipStore;
        if (active == null) {
            return;
        }
        exportClipsButton.setEnabled(false);
        clipsSummaryView.setText("Exporting saved detection clips…");
        active.exportAll(destination, (count, error) -> runOnUiThread(() -> {
            exportClipsButton.setEnabled(!savedClips.isEmpty());
            if (error != null) {
                clipsSummaryView.setText("Export failed: " + error.getMessage());
                return;
            }
            statusView.setTextColor(ACCENT);
            statusView.setText("Exported " + count + " detection clips");
            renderClips();
        }));
    }

    private void releaseClipPlayer() {
        releaseClipPlayer(clipPlayer);
    }

    private void releaseClipPlayer(MediaPlayer expected) {
        MediaPlayer active = clipPlayer;
        if (active != expected) {
            if (expected != null) {
                expected.release();
            }
            return;
        }
        clipPlayer = null;
        if (active != null) {
            try {
                if (active.isPlaying()) {
                    active.stop();
                }
            } catch (IllegalStateException ignored) {
                // It may already be complete.
            }
            active.release();
        }
        File temporary = clipPlaybackFile;
        clipPlaybackFile = null;
        if (temporary != null && temporary.exists()) {
            temporary.delete();
        }
    }

    @Override
    public void onStopped() {
        boolean failed = hadError;
        listening = false;
        log("stop", 0.0f, failed ? "after_error" : "user");
        runOnUiThread(() -> {
            startStopButton.setText("Start listening");
            startStopButton.setEnabled(true);
            if (!failed) {
                statusView.setTextColor(FOREGROUND);
                statusView.setText("Stopped");
            }
        });
    }

    @Override
    public void onError(Throwable error) {
        hadError = true;
        listening = false;
        String message = error.getMessage() == null
                ? error.getClass().getSimpleName()
                : error.getMessage();
        log("error", 0.0f, message);
        runOnUiThread(() -> {
            startStopButton.setText("Start listening");
            startStopButton.setEnabled(true);
            statusView.setTextColor(DETECTED);
            statusView.setText("Error: " + message);
        });
    }

    private void log(String event, float score, String detail) {
        EvaluationLogger active = logger;
        if (active != null) {
            active.event(event, score, threshold, detail);
        }
    }

    @Override
    protected void onDestroy() {
        releaseClipPlayer();
        WakeWordAudioMonitor activeMonitor = monitor;
        if (activeMonitor != null) {
            activeMonitor.close();
        }
        WakeWordEngine activeEngine = engine;
        if (activeEngine != null) {
            try {
                activeEngine.close();
            } catch (Exception ignored) {
                // Process teardown will release native resources.
            }
        }
        SoundPool activeCuePool = cuePool;
        cuePool = null;
        if (activeCuePool != null) {
            activeCuePool.release();
        }
        DetectionClipStore activeClipStore = clipStore;
        clipStore = null;
        if (activeClipStore != null) {
            activeClipStore.close();
        }
        initializer.shutdownNow();
        super.onDestroy();
    }

    private TextView text(String value, int sizeSp, boolean bold) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(sizeSp);
        view.setTextColor(FOREGROUND);
        view.setGravity(Gravity.START);
        if (bold) {
            view.setTypeface(view.getTypeface(), android.graphics.Typeface.BOLD);
        }
        return view;
    }

    private LinearLayout.LayoutParams matchWidth() {
        return new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
