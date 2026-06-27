package com.mindspore.facedetection.ui;

import android.graphics.Bitmap;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.view.View;
import android.widget.ImageButton;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.mindspore.common.base.mvp.BaseActivity;
import com.mindspore.facedetection.R;
import com.mindspore.facedetection.bean.FaceResultBean;
import com.mindspore.facedetection.camera.CameraPreview;
import com.mindspore.facedetection.help.FaceDetectMobile;
import com.mindspore.facedetection.view.FaceOverlayView;

import java.util.List;

/**
 * Real-time face detection using Camera2 API
 * ARouter path: /facedetection/FaceCameraActivity
 */
@Route(path = "/facedetection/FaceCameraActivity")
public class FaceCameraActivity extends BaseActivity {

    private static final String TAG = "FaceCameraActivity";

    private CameraPreview cameraPreview;
    private FaceOverlayView overlayView;
    private TextView tvFaceCount;
    private ImageButton btnTakePhoto;

    private FaceDetectMobile faceDetect;
    private HandlerThread inferenceThread;
    private Handler inferenceHandler;

    private volatile boolean isProcessing = false;

    @Override
    public int getLayout() {
        return R.layout.activity_face_camera;
    }

    @Override
    protected void init() {
        cameraPreview = findViewById(R.id.camera_preview);
        overlayView = findViewById(R.id.face_overlay);
        tvFaceCount = findViewById(R.id.tv_face_count);
        btnTakePhoto = findViewById(R.id.btn_take_photo);

        // Initialize face detector
        faceDetect = new FaceDetectMobile();
        boolean loaded = faceDetect.loadModelFromBuf(getAssets());
        if (!loaded) {
            Toast.makeText(this, "Failed to load face model", Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        // Background thread for inference
        inferenceThread = new HandlerThread("FaceInference");
        inferenceThread.start();
        inferenceHandler = new Handler(inferenceThread.getLooper());

        // Camera frame callback — run inference on each 1s frame
        cameraPreview.addImageRecognitionDataCallBack(bitmap -> {
            if (bitmap == null || isProcessing) return;
            isProcessing = true;

            inferenceHandler.post(() -> {
                try {
                    String result = faceDetect.MindSporeRunNet(bitmap);
                    List<FaceResultBean> faces = FaceResultBean.parse(result);

                    runOnUiThread(() -> {
                        overlayView.setFaceResults(faces,
                                bitmap.getWidth(), bitmap.getHeight());
                        // Update face count badge
                        if (faces.size() > 0) {
                            tvFaceCount.setVisibility(View.VISIBLE);
                            tvFaceCount.setText(faces.size() + " face" + (faces.size() > 1 ? "s" : ""));
                        } else {
                            tvFaceCount.setVisibility(View.GONE);
                        }
                    });
                } catch (Exception e) {
                    e.printStackTrace();
                } finally {
                    isProcessing = false;
                }
            });
        });

        // Take photo button
        btnTakePhoto.setOnClickListener(v -> cameraPreview.takePicture());
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (cameraPreview != null) {
            cameraPreview.onResume(this);
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (cameraPreview != null) {
            cameraPreview.onPause();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (faceDetect != null) {
            faceDetect.unload();
        }
        if (inferenceThread != null) {
            inferenceThread.quitSafely();
        }
    }
}
