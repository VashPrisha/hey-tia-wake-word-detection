package org.airawat.heytia;

import android.content.Context;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Stateful LiveKit WakeWord v2 ONNX runtime.
 *
 * Contract: mono 16 kHz PCM, consecutive 1,280-sample (80 ms) frames,
 * 25 silent warm-up frames, and persistent state tensors between frames.
 */
public final class WakeWordEngine implements AutoCloseable {
    public static final int SAMPLE_RATE = 16_000;
    public static final int FRAME_SAMPLES = 1_280;
    public static final int WARMUP_FRAMES = 25;
    private static final String MODEL_ASSET = "hey_tia.onnx";
    private static final String AUDIO_INPUT = "chunk";
    private static final String SCORE_OUTPUT = "score";

    private final OrtEnvironment environment;
    private final OrtSession.SessionOptions sessionOptions;
    private final OrtSession session;
    private final List<StateTensor> zeroState;
    private List<StateTensor> warmState;
    private List<StateTensor> state;
    private final float[] pending = new float[FRAME_SAMPLES];
    private int pendingSize;

    public WakeWordEngine(Context context) throws IOException, OrtException {
        environment = OrtEnvironment.getEnvironment();
        sessionOptions = new OrtSession.SessionOptions();
        sessionOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        sessionOptions.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
        sessionOptions.setInterOpNumThreads(1);
        sessionOptions.setIntraOpNumThreads(
                Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors())));
        // Mirrors LiveKit's official runtime guard for incorrect ARM64 KleidiAI results.
        sessionOptions.addConfigEntry("mlas.disable_kleidiai", "1");

        byte[] modelBytes;
        try (InputStream input = context.getAssets().open(MODEL_ASSET)) {
            modelBytes = readAllBytes(input);
        }
        session = environment.createSession(modelBytes, sessionOptions);
        zeroState = inspectAndValidateContract();
        state = deepCopy(zeroState);

        float[] silence = new float[FRAME_SAMPLES];
        for (int i = 0; i < WARMUP_FRAMES; i++) {
            runFrame(silence);
        }
        warmState = deepCopy(state);
        reset();
    }

    /** Feed any number of signed PCM16 samples and return the maximum completed-frame score. */
    public synchronized float acceptPcm16(short[] pcm, int count) throws OrtException {
        if (count < 0 || count > pcm.length) {
            throw new IllegalArgumentException("Invalid PCM sample count: " + count);
        }
        float maxScore = 0.0f;
        for (int i = 0; i < count; i++) {
            pending[pendingSize++] = pcm[i] / 32768.0f;
            if (pendingSize == FRAME_SAMPLES) {
                maxScore = Math.max(maxScore, runFrame(pending));
                pendingSize = 0;
            }
        }
        return maxScore;
    }

    /** Restore the official post-warm-up state after a detection or a new session. */
    public synchronized void reset() {
        state = deepCopy(warmState);
        pendingSize = 0;
        Arrays.fill(pending, 0.0f);
    }

    private List<StateTensor> inspectAndValidateContract() throws OrtException {
        Map<String, NodeInfo> inputs = session.getInputInfo();
        Map<String, NodeInfo> outputs = session.getOutputInfo();
        NodeInfo audioNode = inputs.get(AUDIO_INPUT);
        if (audioNode == null || !(audioNode.getInfo() instanceof TensorInfo)) {
            throw new IllegalStateException("Model is missing float tensor input 'chunk'.");
        }
        TensorInfo audioInfo = (TensorInfo) audioNode.getInfo();
        if (audioInfo.type != OnnxJavaType.FLOAT
                || !Arrays.equals(audioInfo.getShape(), new long[]{1, FRAME_SAMPLES})) {
            throw new IllegalStateException(
                    "Expected chunk shape [1,1280] float, got " + audioInfo);
        }
        if (!outputs.containsKey(SCORE_OUTPUT)) {
            throw new IllegalStateException("Model is missing output 'score'.");
        }

        List<StateTensor> tensors = new ArrayList<>();
        for (Map.Entry<String, NodeInfo> entry : inputs.entrySet()) {
            String inputName = entry.getKey();
            if (AUDIO_INPUT.equals(inputName)) {
                continue;
            }
            if (!(entry.getValue().getInfo() instanceof TensorInfo)) {
                throw new IllegalStateException("Non-tensor state input: " + inputName);
            }
            TensorInfo info = (TensorInfo) entry.getValue().getInfo();
            long[] shape = info.getShape();
            int elements = checkedElementCount(inputName, shape);
            String outputName = inputName + "_out";
            if (!outputs.containsKey(outputName)) {
                throw new IllegalStateException("Missing state output: " + outputName);
            }
            if (info.type == OnnxJavaType.FLOAT) {
                tensors.add(StateTensor.floats(inputName, outputName, shape, new float[elements]));
            } else if (info.type == OnnxJavaType.INT64) {
                tensors.add(StateTensor.longs(inputName, outputName, shape, new long[elements]));
            } else {
                throw new IllegalStateException(
                        "Unsupported state type for " + inputName + ": " + info.type);
            }
        }
        if (tensors.isEmpty()) {
            throw new IllegalStateException("Streaming model has no persistent state tensors.");
        }
        return tensors;
    }

    private float runFrame(float[] frame) throws OrtException {
        if (frame.length != FRAME_SAMPLES) {
            throw new IllegalArgumentException("A frame must contain exactly 1,280 samples.");
        }
        Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
        List<OnnxTensor> ownedInputs = new ArrayList<>();
        try {
            OnnxTensor audio = OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(frame), new long[]{1, FRAME_SAMPLES});
            inputs.put(AUDIO_INPUT, audio);
            ownedInputs.add(audio);
            for (StateTensor stateTensor : state) {
                OnnxTensor tensor = stateTensor.toOnnxTensor(environment);
                inputs.put(stateTensor.inputName, tensor);
                ownedInputs.add(tensor);
            }

            try (OrtSession.Result result = session.run(inputs)) {
                OnnxTensor scoreTensor = asTensor(result, SCORE_OUTPUT);
                FloatBuffer scoreBuffer = scoreTensor.getFloatBuffer();
                if (scoreBuffer == null || !scoreBuffer.hasRemaining()) {
                    throw new IllegalStateException("The score output is not a float tensor.");
                }
                float score = scoreBuffer.get();
                if (!Float.isFinite(score)) {
                    throw new IllegalStateException("The model returned a non-finite score.");
                }

                List<StateTensor> nextState = new ArrayList<>(state.size());
                for (StateTensor previous : state) {
                    OnnxTensor output = asTensor(result, previous.outputName);
                    if (previous.type == OnnxJavaType.FLOAT) {
                        FloatBuffer buffer = output.getFloatBuffer();
                        float[] values = new float[previous.elementCount()];
                        if (buffer == null || buffer.remaining() != values.length) {
                            throw new IllegalStateException(
                                    "Unexpected output size for " + previous.outputName);
                        }
                        buffer.get(values);
                        nextState.add(StateTensor.floats(
                                previous.inputName, previous.outputName, previous.shape, values));
                    } else {
                        LongBuffer buffer = output.getLongBuffer();
                        long[] values = new long[previous.elementCount()];
                        if (buffer == null || buffer.remaining() != values.length) {
                            throw new IllegalStateException(
                                    "Unexpected output size for " + previous.outputName);
                        }
                        buffer.get(values);
                        nextState.add(StateTensor.longs(
                                previous.inputName, previous.outputName, previous.shape, values));
                    }
                }
                state = nextState;
                return score;
            }
        } finally {
            for (OnnxTensor tensor : ownedInputs) {
                tensor.close();
            }
        }
    }

    private static OnnxTensor asTensor(OrtSession.Result result, String name) {
        OnnxValue value = result.get(name)
                .orElseThrow(() -> new IllegalStateException("Missing model output: " + name));
        if (!(value instanceof OnnxTensor)) {
            throw new IllegalStateException("Model output is not a tensor: " + name);
        }
        return (OnnxTensor) value;
    }

    private static int checkedElementCount(String name, long[] shape) {
        long count = 1;
        for (long dimension : shape) {
            if (dimension <= 0) {
                throw new IllegalStateException(
                        "State input has a dynamic/invalid shape: " + name + " "
                                + Arrays.toString(shape));
            }
            count = Math.multiplyExact(count, dimension);
        }
        if (count > Integer.MAX_VALUE) {
            throw new IllegalStateException("State tensor is too large: " + name);
        }
        return (int) count;
    }

    private static byte[] readAllBytes(InputStream input) throws IOException {
        byte[] buffer = new byte[16 * 1024];
        java.io.ByteArrayOutputStream output = new java.io.ByteArrayOutputStream();
        int read;
        while ((read = input.read(buffer)) != -1) {
            output.write(buffer, 0, read);
        }
        return output.toByteArray();
    }

    private static List<StateTensor> deepCopy(List<StateTensor> source) {
        List<StateTensor> copy = new ArrayList<>(source.size());
        for (StateTensor tensor : source) {
            copy.add(tensor.copy());
        }
        return copy;
    }

    @Override
    public synchronized void close() throws OrtException {
        session.close();
        sessionOptions.close();
    }

    private static final class StateTensor {
        final String inputName;
        final String outputName;
        final OnnxJavaType type;
        final long[] shape;
        final float[] floatValues;
        final long[] longValues;

        private StateTensor(
                String inputName,
                String outputName,
                OnnxJavaType type,
                long[] shape,
                float[] floatValues,
                long[] longValues) {
            this.inputName = inputName;
            this.outputName = outputName;
            this.type = type;
            this.shape = shape.clone();
            this.floatValues = floatValues;
            this.longValues = longValues;
        }

        static StateTensor floats(
                String inputName, String outputName, long[] shape, float[] values) {
            return new StateTensor(
                    inputName, outputName, OnnxJavaType.FLOAT, shape, values, null);
        }

        static StateTensor longs(
                String inputName, String outputName, long[] shape, long[] values) {
            return new StateTensor(
                    inputName, outputName, OnnxJavaType.INT64, shape, null, values);
        }

        int elementCount() {
            return type == OnnxJavaType.FLOAT ? floatValues.length : longValues.length;
        }

        StateTensor copy() {
            if (type == OnnxJavaType.FLOAT) {
                return floats(inputName, outputName, shape, floatValues.clone());
            }
            return longs(inputName, outputName, shape, longValues.clone());
        }

        OnnxTensor toOnnxTensor(OrtEnvironment environment) throws OrtException {
            if (type == OnnxJavaType.FLOAT) {
                return OnnxTensor.createTensor(
                        environment, FloatBuffer.wrap(floatValues), shape);
            }
            return OnnxTensor.createTensor(environment, LongBuffer.wrap(longValues), shape);
        }
    }
}
