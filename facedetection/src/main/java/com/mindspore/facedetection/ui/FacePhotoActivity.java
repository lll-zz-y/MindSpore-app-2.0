package com.mindspore.facedetection.ui;

import android.content.Intent;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.provider.MediaStore;
import android.view.View;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.Toast;

import androidx.annotation.Nullable;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.mindspore.common.base.mvp.BaseActivity;
import com.mindspore.facedetection.R;
import com.mindspore.facedetection.bean.FaceResultBean;
import com.mindspore.facedetection.help.FaceDetectMobile;
import com.mindspore.facedetection.util.BitmapUtils;
import com.mindspore.facedetection.view.FaceOverlayView;

import java.util.List;

/**
 * Photo-based face detection — pick from gallery or take photo
 * ARouter path: /facedetection/FacePhotoActivity
 */
@Route(path = "/facedetection/FacePhotoActivity")
public class FacePhotoActivity extends BaseActivity {

    private static final int REQUEST_SELECT_PHOTO = 1001;
    private static final int REQUEST_TAKE_PHOTO  = 1002;

    private ImageView ivPhoto;
    private FaceOverlayView overlayView;
    private ImageButton btnSelectPhoto;

    private FaceDetectMobile faceDetect;
    private HandlerThread inferenceThread;
    private Handler inferenceHandler;

    @Override
    public int getLayout() {
        return R.layout.activity_face_photo;
    }

    @Override
    protected void init() {
        ivPhoto = findViewById(R.id.iv_photo);
        overlayView = findViewById(R.id.face_overlay);
        btnSelectPhoto = findViewById(R.id.btn_select_photo);

        // Load model
        faceDetect = new FaceDetectMobile();
        if (!faceDetect.loadModelFromBuf(getAssets())) {
            Toast.makeText(this, "Failed to load model", Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        inferenceThread = new HandlerThread("FacePhotoInference");
        inferenceThread.start();
        inferenceHandler = new Handler(inferenceThread.getLooper());

        // Select photo button
        btnSelectPhoto.setOnClickListener(v -> openGallery());

        // Long press to take photo
        btnSelectPhoto.setOnLongClickListener(v -> {
            openCamera();
            return true;
        });
    }

    private void openGallery() {
        Intent intent = new Intent(Intent.ACTION_PICK);
        intent.setType("image/*");
        startActivityForResult(intent, REQUEST_SELECT_PHOTO);
    }

    private void openCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        if (intent.resolveActivity(getPackageManager()) != null) {
            startActivityForResult(intent, REQUEST_TAKE_PHOTO);
        } else {
            Toast.makeText(this, "No camera app found", Toast.LENGTH_SHORT).show();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;

        Uri imageUri = null;
        if (requestCode == REQUEST_SELECT_PHOTO && data.getData() != null) {
            imageUri = data.getData();
        } else if (requestCode == REQUEST_TAKE_PHOTO && data.getData() != null) {
            imageUri = data.getData();
        }

        if (imageUri != null) {
            runDetection(imageUri);
        }
    }

    private void runDetection(Uri imageUri) {
        Bitmap bitmap = BitmapUtils.getBitmapFormUri(this, imageUri);
        if (bitmap == null) {
            Toast.makeText(this, "Failed to load image", Toast.LENGTH_SHORT).show();
            return;
        }

        ivPhoto.setImageBitmap(bitmap);

        inferenceHandler.post(() -> {
            try {
                String result = faceDetect.MindSporeRunNet(bitmap);
                List<FaceResultBean> faces = FaceResultBean.parse(result);

                runOnUiThread(() -> {
                    overlayView.setFaceResults(faces,
                            bitmap.getWidth(), bitmap.getHeight());
                    Toast.makeText(FacePhotoActivity.this,
                            "Detected " + faces.size() + " face(s)",
                            Toast.LENGTH_SHORT).show();
                });
            } catch (Exception e) {
                e.printStackTrace();
            }
        });
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (faceDetect != null) faceDetect.unload();
        if (inferenceThread != null) inferenceThread.quitSafely();
    }
}
