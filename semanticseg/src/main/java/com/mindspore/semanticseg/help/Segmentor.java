package com.mindspore.semanticseg.help;

import android.content.res.AssetManager;
import android.graphics.Bitmap;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;

/**
 * JNI bridge for DeepLabV3 semantic segmentation model
 */
public class Segmentor {

    static {
        System.loadLibrary("semanticseg");
    }

    private long netEnv = 0;

    private native long loadModel(AssetManager assetManager, ByteBuffer modelBuffer, int numThread);
    private native byte[] runNet(long netEnv, Bitmap img, int[] outDims);
    private native void unloadModel(long netEnv);

    public boolean loadModelFromBuf(AssetManager assetManager) {
        ByteBuffer buffer = loadModelFile(assetManager, "model/deeplabv3.ms");
        if (buffer == null) {
            return false;
        }
        netEnv = loadModel(assetManager, buffer, 2);
        return netEnv != 0;
    }

    /**
     * Run semantic segmentation
     * @param bitmap input image
     * @return SegResult with class index array and dimensions, or null on failure
     */
    public SegResult runSegmentation(Bitmap bitmap) {
        if (netEnv == 0 || bitmap == null) return null;
        int[] dims = new int[2];
        byte[] classIndices = runNet(netEnv, bitmap, dims);
        if (classIndices == null) return null;
        return new SegResult(classIndices, dims[0], dims[1]);
    }

    public void unload() {
        if (netEnv != 0) {
            unloadModel(netEnv);
            netEnv = 0;
        }
    }

    public boolean isLoaded() { return netEnv != 0; }

    private ByteBuffer loadModelFile(AssetManager assetManager, String modelPath) {
        try (InputStream is = assetManager.open(modelPath)) {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            byte[] chunk = new byte[8192];
            int read;
            while ((read = is.read(chunk)) != -1) {
                output.write(chunk, 0, read);
            }
            byte[] bytes = output.toByteArray();
            if (bytes.length == 0) return null;
            ByteBuffer buffer = ByteBuffer.allocateDirect(bytes.length);
            buffer.put(bytes);
            buffer.flip();
            return buffer;
        } catch (IOException e) {
            e.printStackTrace();
            return null;
        }
    }

    /**
     * Result container for segmentation output
     */
    public static class SegResult {
        public final byte[] classIndices;  // one byte per pixel, class ID 0-20
        public final int width;
        public final int height;

        SegResult(byte[] classIndices, int width, int height) {
            this.classIndices = classIndices;
            this.width = width;
            this.height = height;
        }
    }
}
