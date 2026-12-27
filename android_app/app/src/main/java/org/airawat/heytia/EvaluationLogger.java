package org.airawat.heytia;

import android.content.Context;
import android.os.SystemClock;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;

/** Small private CSV log for long negative-audio and real-speaker evaluation sessions. */
public final class EvaluationLogger {
    private final File file;
    private final long sessionStartedElapsed = SystemClock.elapsedRealtime();

    public EvaluationLogger(Context context) throws IOException {
        File directory = new File(context.getFilesDir(), "evaluation");
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IOException("Could not create evaluation directory.");
        }
        file = new File(directory, "events.csv");
        if (!file.exists()) {
            append("utc_time,session_seconds,event,score,threshold,detail\n");
        }
    }

    public synchronized void event(String event, float score, float threshold, String detail) {
        String safeDetail = detail == null ? "" : detail.replace(',', ';').replace('\n', ' ');
        double seconds = (SystemClock.elapsedRealtime() - sessionStartedElapsed) / 1_000.0;
        String row = String.format(
                Locale.US,
                "%s,%.3f,%s,%.6f,%.3f,%s%n",
                utcNow(),
                seconds,
                event,
                score,
                threshold,
                safeDetail);
        try {
            append(row);
        } catch (IOException ignored) {
            // Logging must never stop inference.
        }
    }

    public String getDisplayPath() {
        return file.getAbsolutePath();
    }

    private void append(String text) throws IOException {
        try (FileOutputStream output = new FileOutputStream(file, true)) {
            output.write(text.getBytes(StandardCharsets.UTF_8));
        }
    }

    private static String utcNow() {
        SimpleDateFormat format = new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US);
        format.setTimeZone(TimeZone.getTimeZone("UTC"));
        return format.format(new Date());
    }
}
