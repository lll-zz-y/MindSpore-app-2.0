package com.mindspore.semanticseg.ui;

import android.graphics.Bitmap;
import android.os.Handler;
import android.os.HandlerThread;
import android.widget.ImageButton;
import android.widget.TextView;
import android.widget.Toast;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.mindspore.common.base.mvp.BaseActivity;
import com.mindspore.semanticseg.R;
import com.mindspore.semanticseg.camera.CameraPreview;
import com.mindspore.semanticseg.help.Segmentor;
import com.mindspore.semanticseg.view.SegOverlayView;

/**
 * Real-time semantic segmentation using DeepLabV3
 */
@Route(path = "/semanticseg/SegCameraActivity")
public class SegCameraActivity extends BaseActivity {

    private CameraPreview cameraPreview;
    private SegOverlayView overlayView;
    private ImageButton btnToggleMode;
    private TextView tvObjectStats;
    private Segmentor segmentor;
    private HandlerThread inferenceThread;
    private Handler inferenceHandler;
    private volatile boolean isProcessing = false;

    @Override
    public int getLayout() { return R.layout.activity_face_camera; }

    @Override
    protected void init() {
        cameraPreview = findViewById(R.id.camera_preview);
        overlayView = findViewById(R.id.face_overlay);
        btnToggleMode = findViewById(R.id.btn_toggle_mode);
        tvObjectStats = findViewById(R.id.tv_object_stats);

        // Mode toggle
        btnToggleMode.setOnClickListener(v -> {
            overlayView.toggleViewMode();
            String modeName = overlayView.getViewMode().name();
            btnToggleMode.setContentDescription("Mode: " + modeName);
            Toast.makeText(this, "View: " + modeName, Toast.LENGTH_SHORT).show();
        });

        // Hide take photo button (not needed for segmentation demo)
        findViewById(R.id.btn_take_photo).setVisibility(android.view.View.GONE);
        // Hide face count text
        findViewById(R.id.tv_face_count).setVisibility(android.view.View.GONE);

        segmentor = new Segmentor();
        if (!segmentor.loadModelFromBuf(getAssets())) {
            Toast.makeText(this, "Failed to load segmentation model", Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        inferenceThread = new HandlerThread("SegInference");
        inferenceThread.start();
        inferenceHandler = new Handler(inferenceThread.getLooper());

        cameraPreview.addImageRecognitionDataCallBack(bitmap -> {
            if (bitmap == null || isProcessing) return;
            isProcessing = true;
            inferenceHandler.post(() -> {
                try {
                    Segmentor.SegResult result = segmentor.runSegmentation(bitmap);
                    runOnUiThread(() -> {
                        overlayView.setSegResult(result,
                                bitmap.getWidth(), bitmap.getHeight());
                        updateObjectStatsText();
                    });
                } catch (Exception e) {
                    e.printStackTrace();
                } finally {
                    isProcessing = false;
                }
            });
        });
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (cameraPreview != null) cameraPreview.onResume(this);
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (cameraPreview != null) cameraPreview.onPause();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (segmentor != null) segmentor.unload();
        if (inferenceThread != null) inferenceThread.quitSafely();
    }

    private void updateObjectStatsText() {
        if (tvObjectStats == null) return;
        int personCount = overlayView.getObjectCount(15);
        int carCount = overlayView.getObjectCount(7);
        StringBuilder sb = new StringBuilder();
        if (personCount > 0) sb.append("Person: ").append(personCount);
        if (carCount > 0) {
            if (sb.length() > 0) sb.append("  ");
            sb.append("Car: ").append(carCount);
        }
        if (sb.length() > 0) {
            tvObjectStats.setText(sb.toString());
            tvObjectStats.setVisibility(android.view.View.VISIBLE);
        } else {
            tvObjectStats.setVisibility(android.view.View.GONE);
        }
    }
}
