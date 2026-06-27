package com.mindspore.facedetection.help;

import android.content.res.AssetManager;
import android.graphics.Bitmap;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;

/**
 * JNI bridge for CenterFace face detection model
 */
public class FaceDetectMobile {

    static {
        System.loadLibrary("facedetect");
    }

    private long netEnv = 0;

    // Native methods
    private native long loadModel(AssetManager assetManager, ByteBuffer modelBuffer, int numThread);
    private native String runNet(long netEnv, Bitmap img);
    private native void unloadModel(long netEnv);

    /**
     * Load model from assets and initialize inference session
     */
    public boolean loadModelFromBuf(AssetManager assetManager) {
        ByteBuffer buffer = loadModelFile(assetManager, "model/face_stick.ms");
        if (buffer == null) {
            return false;
        }
        netEnv = loadModel(assetManager, buffer, 2);
        return netEnv != 0;
    }

    /**
     * Run face detection on bitmap
     * @return semicolon-separated detection results string
     */
    public String MindSporeRunNet(Bitmap bitmap) {
        if (netEnv == 0 || bitmap == null) {
            return "";
        }
        return runNet(netEnv, bitmap);
    }

    /**
     * Release model resources
     */
    public void unload() {
        if (netEnv != 0) {
            unloadModel(netEnv);
            netEnv = 0;
        }
    }

    public boolean isLoaded() {
        return netEnv != 0;
    }

    private ByteBuffer loadModelFile(AssetManager assetManager, String modelPath) {
        try (InputStream is = assetManager.open(modelPath)) {
            byte[] bytes = new byte[is.available()];
            int read = is.read(bytes);
            if (read <= 0) return null;
            ByteBuffer buffer = ByteBuffer.allocateDirect(bytes.length);
            buffer.put(bytes);
            buffer.flip();
            return buffer;
        } catch (IOException e) {
            e.printStackTrace();
            return null;
        }
    }
}
