package org.airawat.heytia;

import android.content.ContentResolver;
import android.content.Context;
import android.net.Uri;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Properties;
import java.util.TimeZone;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/** Stores immutable pre-detection PCM snapshots in app-private storage. */
public final class DetectionClipStore implements AutoCloseable {
    public interface Callback<T> {
        void complete(T result, Throwable error);
    }

    public static final class DetectionClip {
        public final File audioFile;
        public final long capturedMillis;
        public final float score;
        public final float threshold;
        public final int sampleCount;

        DetectionClip(
                File audioFile,
                long capturedMillis,
                float score,
                float threshold,
                int sampleCount) {
            this.audioFile = audioFile;
            this.capturedMillis = capturedMillis;
            this.score = score;
            this.threshold = threshold;
            this.sampleCount = sampleCount;
        }
    }

    private static final int SAMPLE_RATE = WakeWordEngine.SAMPLE_RATE;
    private static final String META_SUFFIX = ".properties";

    private final File directory;
    private final ContentResolver resolver;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();

    public DetectionClipStore(Context context) throws IOException {
        directory = new File(context.getFilesDir(), "detection_clips");
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IOException("Could not create detection clip directory.");
        }
        resolver = context.getContentResolver();
    }

    public File getDirectory() {
        return directory;
    }

    public void save(
            short[] pcm,
            float score,
            float threshold,
            Callback<DetectionClip> callback) {
        final short[] ownedPcm = Arrays.copyOf(pcm, pcm.length);
        final long capturedMillis = System.currentTimeMillis();
        worker.submit(() -> {
            DetectionClip result = null;
            Throwable failure = null;
            try {
                String stem = "hey_tia_" + capturedMillis;
                File wav = new File(directory, stem + ".wav");
                File partial = new File(directory, stem + ".wav.part");
                writeWav(partial, ownedPcm);
                if (wav.exists() && !wav.delete()) {
                    throw new IOException("Could not replace an existing detection clip.");
                }
                if (!partial.renameTo(wav)) {
                    throw new IOException("Could not finalize detection WAV.");
                }
                wav.setLastModified(capturedMillis);
                writeMetadata(wav, capturedMillis, score, threshold, ownedPcm.length);
                result = new DetectionClip(
                        wav,
                        capturedMillis,
                        score,
                        threshold,
                        ownedPcm.length);
            } catch (Throwable error) {
                failure = error;
            }
            callback.complete(result, failure);
        });
    }

    public void list(Callback<List<DetectionClip>> callback) {
        worker.submit(() -> {
            List<DetectionClip> clips = null;
            Throwable failure = null;
            try {
                clips = listNow();
            } catch (Throwable error) {
                failure = error;
            }
            callback.complete(clips, failure);
        });
    }

    public void delete(DetectionClip clip, Callback<Boolean> callback) {
        worker.submit(() -> {
            boolean deleted = false;
            Throwable failure = null;
            try {
                File metadata = metadataFile(clip.audioFile);
                if (metadata.exists() && !metadata.delete()) {
                    throw new IOException("Could not delete clip metadata.");
                }
                deleted = !clip.audioFile.exists() || clip.audioFile.delete();
                if (!deleted) {
                    throw new IOException("Could not delete detection clip.");
                }
            } catch (Throwable error) {
                failure = error;
            }
            callback.complete(deleted, failure);
        });
    }

    public void exportAll(Uri destination, Callback<Integer> callback) {
        worker.submit(() -> {
            Integer exported = null;
            Throwable failure = null;
            try {
                List<DetectionClip> clips = listNow();
                try (OutputStream raw = resolver.openOutputStream(destination, "w");
                     ZipOutputStream zip = raw == null
                             ? null
                             : new ZipOutputStream(new BufferedOutputStream(raw))) {
                    if (zip == null) {
                        throw new IOException("Android did not provide an export stream.");
                    }
                    byte[] buffer = new byte[32 * 1024];
                    for (DetectionClip clip : clips) {
                        ZipEntry entry = new ZipEntry("clips/" + clip.audioFile.getName());
                        entry.setTime(clip.capturedMillis);
                        zip.putNextEntry(entry);
                        try (BufferedInputStream input = new BufferedInputStream(
                                new FileInputStream(clip.audioFile))) {
                            int read;
                            while ((read = input.read(buffer)) >= 0) {
                                if (read > 0) {
                                    zip.write(buffer, 0, read);
                                }
                            }
                        }
                        zip.closeEntry();
                    }
                    ZipEntry manifest = new ZipEntry("detections.csv");
                    zip.putNextEntry(manifest);
                    zip.write(buildCsv(clips).getBytes(StandardCharsets.UTF_8));
                    zip.closeEntry();
                }
                exported = clips.size();
            } catch (Throwable error) {
                failure = error;
            }
            callback.complete(exported, failure);
        });
    }

    private List<DetectionClip> listNow() throws IOException {
        File[] files = directory.listFiles(
                (ignored, name) -> name.startsWith("hey_tia_") && name.endsWith(".wav"));
        if (files == null || files.length == 0) {
            return Collections.emptyList();
        }
        List<DetectionClip> clips = new ArrayList<>(files.length);
        for (File file : files) {
            clips.add(readMetadata(file));
        }
        clips.sort(Comparator.comparingLong((DetectionClip clip) -> clip.capturedMillis).reversed());
        return clips;
    }

    private DetectionClip readMetadata(File wav) throws IOException {
        Properties values = new Properties();
        File metadata = metadataFile(wav);
        if (metadata.exists()) {
            try (FileInputStream input = new FileInputStream(metadata)) {
                values.load(input);
            }
        }
        long captured = parseLong(values.getProperty("captured_millis"), wav.lastModified());
        float score = parseFloat(values.getProperty("score"), Float.NaN);
        float threshold = parseFloat(values.getProperty("threshold"), Float.NaN);
        int samples = (int) parseLong(values.getProperty("sample_count"), samplesFromWav(wav));
        return new DetectionClip(wav, captured, score, threshold, samples);
    }

    private void writeMetadata(
            File wav,
            long capturedMillis,
            float score,
            float threshold,
            int sampleCount) throws IOException {
        Properties values = new Properties();
        values.setProperty("captured_millis", Long.toString(capturedMillis));
        values.setProperty("captured_utc", utc(capturedMillis));
        values.setProperty("score", String.format(Locale.US, "%.6f", score));
        values.setProperty("threshold", String.format(Locale.US, "%.3f", threshold));
        values.setProperty("sample_rate_hz", Integer.toString(SAMPLE_RATE));
        values.setProperty("sample_count", Integer.toString(sampleCount));
        try (FileOutputStream output = new FileOutputStream(metadataFile(wav))) {
            values.store(output, "Hey Tia detection metadata");
        }
    }

    private static File metadataFile(File wav) {
        return new File(wav.getParentFile(), wav.getName() + META_SUFFIX);
    }

    private static int samplesFromWav(File wav) {
        long bytes = Math.max(0L, wav.length() - 44L);
        return (int) Math.min(Integer.MAX_VALUE, bytes / 2L);
    }

    private static long parseLong(String value, long fallback) {
        try {
            return value == null ? fallback : Long.parseLong(value);
        } catch (NumberFormatException ignored) {
            return fallback;
        }
    }

    private static float parseFloat(String value, float fallback) {
        try {
            return value == null ? fallback : Float.parseFloat(value);
        } catch (NumberFormatException ignored) {
            return fallback;
        }
    }

    private static void writeWav(File destination, short[] pcm) throws IOException {
        int dataBytes = Math.multiplyExact(pcm.length, 2);
        try (BufferedOutputStream output = new BufferedOutputStream(
                new FileOutputStream(destination))) {
            output.write(new byte[]{'R', 'I', 'F', 'F'});
            writeLittleInt(output, 36 + dataBytes);
            output.write(new byte[]{'W', 'A', 'V', 'E'});
            output.write(new byte[]{'f', 'm', 't', ' '});
            writeLittleInt(output, 16);
            writeLittleShort(output, 1);
            writeLittleShort(output, 1);
            writeLittleInt(output, SAMPLE_RATE);
            writeLittleInt(output, SAMPLE_RATE * 2);
            writeLittleShort(output, 2);
            writeLittleShort(output, 16);
            output.write(new byte[]{'d', 'a', 't', 'a'});
            writeLittleInt(output, dataBytes);
            for (short sample : pcm) {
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

    private static String buildCsv(List<DetectionClip> clips) {
        StringBuilder csv = new StringBuilder(
                "file,captured_utc,score,threshold,sample_rate_hz,samples,duration_seconds\n");
        for (DetectionClip clip : clips) {
            csv.append(csv(clip.audioFile.getName())).append(',')
                    .append(csv(utc(clip.capturedMillis))).append(',')
                    .append(String.format(Locale.US, "%.6f", clip.score)).append(',')
                    .append(String.format(Locale.US, "%.3f", clip.threshold)).append(',')
                    .append(SAMPLE_RATE).append(',')
                    .append(clip.sampleCount).append(',')
                    .append(String.format(Locale.US, "%.3f", clip.sampleCount / (double) SAMPLE_RATE))
                    .append('\n');
        }
        return csv.toString();
    }

    private static String csv(String value) {
        return '"' + value.replace("\"", "\"\"") + '"';
    }

    private static String utc(long millis) {
        SimpleDateFormat format = new SimpleDateFormat(
                "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'",
                Locale.US);
        format.setTimeZone(TimeZone.getTimeZone("UTC"));
        return format.format(new Date(millis));
    }

    @Override
    public void close() {
        worker.shutdown();
    }
}
