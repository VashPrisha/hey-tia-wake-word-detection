package org.airawat.heytia;

import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Process;
import android.os.SystemClock;

import java.util.concurrent.atomic.AtomicBoolean;

/** Captures mono PCM16 and feeds complete, non-overlapping 80 ms frames. */
public final class WakeWordAudioMonitor implements AutoCloseable {
    public interface Listener {
        void onStarted(String audioSourceName);

        void onFrame(float score, double inferenceMilliseconds);

        void onDetected(float score, short[] preDetectionPcm);

        void onStopped();

        void onError(Throwable error);
    }

    private static final long DEFAULT_DEBOUNCE_MILLIS = 2_000L;
    // Match the 2.56-second training/inference context: 32 consecutive 80 ms frames.
    private static final int CAPTURE_CONTEXT_FRAMES = 32;
    private static final int CAPTURE_CONTEXT_SAMPLES =
            CAPTURE_CONTEXT_FRAMES * WakeWordEngine.FRAME_SAMPLES;

    private final WakeWordEngine engine;
    private final Listener listener;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private volatile float threshold = 0.50f;
    private volatile AudioRecord recorder;
    private Thread captureThread;

    public WakeWordAudioMonitor(WakeWordEngine engine, Listener listener) {
        this.engine = engine;
        this.listener = listener;
    }

    public void setThreshold(float threshold) {
        if (threshold <= 0.0f || threshold >= 1.0f) {
            throw new IllegalArgumentException("Threshold must be between 0 and 1.");
        }
        this.threshold = threshold;
    }

    public synchronized void start(boolean unprocessedSupported) {
        if (!running.compareAndSet(false, true)) {
            return;
        }
        int source = unprocessedSupported
                ? MediaRecorder.AudioSource.UNPROCESSED
                : MediaRecorder.AudioSource.VOICE_RECOGNITION;
        String sourceName = unprocessedSupported ? "UNPROCESSED" : "VOICE_RECOGNITION";
        captureThread = new Thread(() -> captureLoop(source, sourceName), "HeyTiaAudio");
        captureThread.start();
    }

    public synchronized void stop() {
        running.set(false);
        AudioRecord active = recorder;
        if (active != null) {
            try {
                active.stop();
            } catch (IllegalStateException ignored) {
                // The capture thread may already have stopped it.
            }
        }
    }

    private void captureLoop(int source, String sourceName) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO);
        AudioRecord localRecorder = null;
        try {
            int minimum = AudioRecord.getMinBufferSize(
                    WakeWordEngine.SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT);
            if (minimum <= 0) {
                throw new IllegalStateException("Android rejected the 16 kHz mono audio format.");
            }
            int bufferBytes = Math.max(minimum, WakeWordEngine.FRAME_SAMPLES * 2 * 4);
            AudioFormat format = new AudioFormat.Builder()
                    .setSampleRate(WakeWordEngine.SAMPLE_RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                    .build();
            localRecorder = new AudioRecord.Builder()
                    .setAudioSource(source)
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(bufferBytes)
                    .build();
            if (localRecorder.getState() != AudioRecord.STATE_INITIALIZED) {
                throw new IllegalStateException("Microphone initialization failed.");
            }
            recorder = localRecorder;
            engine.reset();
            localRecorder.startRecording();
            listener.onStarted(sourceName);

            short[] frame = new short[WakeWordEngine.FRAME_SAMPLES];
            short[] contextRing = new short[CAPTURE_CONTEXT_SAMPLES];
            int contextWrite = 0;
            int contextFilled = 0;
            long lastDetection = Long.MIN_VALUE / 2;
            while (running.get()) {
                int filled = 0;
                while (filled < frame.length && running.get()) {
                    int read = localRecorder.read(
                            frame,
                            filled,
                            frame.length - filled,
                            AudioRecord.READ_BLOCKING);
                    if (read < 0) {
                        throw new IllegalStateException("AudioRecord read failed: " + read);
                    }
                    filled += read;
                }
                if (!running.get() || filled != frame.length) {
                    break;
                }

                int firstPart = Math.min(frame.length, contextRing.length - contextWrite);
                System.arraycopy(frame, 0, contextRing, contextWrite, firstPart);
                if (firstPart < frame.length) {
                    System.arraycopy(
                            frame,
                            firstPart,
                            contextRing,
                            0,
                            frame.length - firstPart);
                }
                contextWrite = (contextWrite + frame.length) % contextRing.length;
                contextFilled = Math.min(contextRing.length, contextFilled + frame.length);

                long started = System.nanoTime();
                float score = engine.acceptPcm16(frame, frame.length);
                double inferenceMs = (System.nanoTime() - started) / 1_000_000.0;
                listener.onFrame(score, inferenceMs);

                long now = SystemClock.elapsedRealtime();
                if (score >= threshold && now - lastDetection >= DEFAULT_DEBOUNCE_MILLIS) {
                    lastDetection = now;
                    short[] context = snapshotRing(contextRing, contextWrite, contextFilled);
                    listener.onDetected(score, context);
                    engine.reset();
                }
            }
        } catch (Throwable error) {
            if (running.get()) {
                listener.onError(error);
            }
        } finally {
            running.set(false);
            recorder = null;
            if (localRecorder != null) {
                try {
                    if (localRecorder.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                        localRecorder.stop();
                    }
                } catch (IllegalStateException ignored) {
                    // Already stopped.
                }
                localRecorder.release();
            }
            listener.onStopped();
        }
    }

    private static short[] snapshotRing(short[] ring, int writeIndex, int filled) {
        short[] snapshot = new short[filled];
        if (filled == 0) {
            return snapshot;
        }
        int start = (writeIndex - filled + ring.length) % ring.length;
        int firstPart = Math.min(filled, ring.length - start);
        System.arraycopy(ring, start, snapshot, 0, firstPart);
        if (firstPart < filled) {
            System.arraycopy(ring, 0, snapshot, firstPart, filled - firstPart);
        }
        return snapshot;
    }

    @Override
    public void close() {
        stop();
        Thread thread = captureThread;
        if (thread != null) {
            try {
                thread.join(1_000L);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }
}
