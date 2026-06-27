package com.mindspore.semanticseg.ui;

import android.app.AlertDialog;
import android.content.ContentValues;
import android.content.Intent;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.os.Handler;
import android.os.HandlerThread;
import android.provider.MediaStore;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.mindspore.common.base.mvp.BaseActivity;
import com.mindspore.semanticseg.R;
import com.mindspore.semanticseg.help.MattingHelper;
import com.mindspore.semanticseg.help.Segmentor;
import com.mindspore.semanticseg.util.BitmapUtils;
import com.mindspore.semanticseg.view.SegOverlayView;
import com.mindspore.semanticseg.view.ViewMode;

import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;

/**
 * Photo-based semantic segmentation — pick from gallery.
 *
 * <p>Extended with:
 * <ul>
 *   <li>3-mode view switching (overlay / side-by-side / mask-only)</li>
 *   <li>Single-class matting on legend tap → transparent PNG → save to album</li>
 *   <li>Automatic bitmap canvas recycling across inference rounds</li>
 * </ul>
 */
@Route(path = "/semanticseg/SegPhotoActivity")
public class SegPhotoActivity extends BaseActivity {

    private static final int REQUEST_SELECT_PHOTO = 1001;

    private ImageView ivPhoto;
    private SegOverlayView overlayView;
    private ImageButton btnSelectPhoto;
    private ImageButton btnToggleMode;
    private TextView tvObjectStats;
    private Segmentor segmentor;
    private HandlerThread inferenceThread;
    private Handler inferenceHandler;
    private volatile boolean isProcessing;

    // Hold reference to the current original bitmap for matting & side-by-side mode
    private Bitmap currentBitmap;
    // Hold reference to the current segmentation result for matting
    private Segmentor.SegResult currentSegResult;

    @Override
    public int getLayout() { return R.layout.activity_face_photo; }

    @Override
    protected void init() {
        ivPhoto = findViewById(R.id.iv_photo);
        overlayView = findViewById(R.id.face_overlay);
        btnSelectPhoto = findViewById(R.id.btn_select_photo);
        btnToggleMode = findViewById(R.id.btn_toggle_mode);
        tvObjectStats = findViewById(R.id.tv_object_stats);

        // --- Mode toggle ---
        btnToggleMode.setOnClickListener(v -> {
            overlayView.toggleViewMode();
            updateModeButtonLabel();
        });

        // --- Category tap → matting ---
        overlayView.setOnCategoryClickListener((classId, label) -> {
            if (isProcessing) {
                Toast.makeText(this, "Inference in progress, please wait", Toast.LENGTH_SHORT).show();
                return;
            }
            if (currentSegResult == null || currentBitmap == null) {
                Toast.makeText(this, "No segmentation result to extract", Toast.LENGTH_SHORT).show();
                return;
            }
            if (!MattingHelper.hasClassPixels(currentSegResult, classId)) {
                Toast.makeText(this, label + " not found in this image", Toast.LENGTH_SHORT).show();
                return;
            }
            showMattingDialog(classId, label);
        });

        // --- Model ---
        segmentor = new Segmentor();
        if (!segmentor.loadModelFromBuf(getAssets())) {
            Toast.makeText(this, "Failed to load model", Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        inferenceThread = new HandlerThread("SegPhotoInference");
        inferenceThread.start();
        inferenceHandler = new Handler(inferenceThread.getLooper());

        btnSelectPhoto.setOnClickListener(v -> {
            if (!isProcessing) openGallery();
        });
    }

    private void updateModeButtonLabel() {
        ViewMode mode = overlayView.getViewMode();
        String label;
        switch (mode) {
            case OVERLAY:      label = "A"; break;
            case SIDE_BY_SIDE: label = "B"; break;
            case MASK_ONLY:    label = "C"; break;
            default:           label = "?";
        }
        // Use a simple text — the button is an ImageButton, but we can set content description
        btnToggleMode.setContentDescription("Mode: " + mode.name());
        Toast.makeText(this, "View: " + mode.name(), Toast.LENGTH_SHORT).show();
    }

    private void openGallery() {
        Intent intent = new Intent(Intent.ACTION_PICK);
        intent.setType("image/*");
        startActivityForResult(intent, REQUEST_SELECT_PHOTO);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;

        Uri imageUri = data.getData();
        if (imageUri == null) return;

        // Recycle previous bitmap if still held
        recycleCurrentBitmap();

        Bitmap bitmap = BitmapUtils.getBitmapFormUri(this, imageUri);
        if (bitmap == null) {
            Toast.makeText(this, "Failed to load image", Toast.LENGTH_SHORT).show();
            return;
        }

        currentBitmap = bitmap;
        ivPhoto.setImageBitmap(bitmap);
        overlayView.setOriginalBitmap(bitmap);
        overlayView.clearCanvas();
        currentSegResult = null;
        btnSelectPhoto.setEnabled(false);
        isProcessing = true;

        inferenceHandler.post(() -> {
            try {
                Segmentor.SegResult result = segmentor.runSegmentation(bitmap);
                currentSegResult = result;
                runOnUiThread(() -> {
                    overlayView.setSegResult(result, bitmap.getWidth(), bitmap.getHeight());
                    updateObjectStatsText();
                    btnSelectPhoto.setEnabled(true);
                    isProcessing = false;
                    Toast.makeText(SegPhotoActivity.this,
                            result == null ? "Segmentation failed" : "Segmentation done",
                            Toast.LENGTH_SHORT).show();
                });
            } catch (Exception e) {
                e.printStackTrace();
                runOnUiThread(() -> {
                    btnSelectPhoto.setEnabled(true);
                    isProcessing = false;
                    Toast.makeText(SegPhotoActivity.this, "Segmentation failed", Toast.LENGTH_SHORT).show();
                });
            }
        });
    }

    // ==================== Matting Dialog ====================

    private void showMattingDialog(int classId, String label) {
        // Extract matte with original-image colors on transparent background
        Bitmap matte = MattingHelper.extractClassPixels(currentSegResult, currentBitmap, classId);
        if (matte == null) {
            Toast.makeText(this, "Failed to extract " + label, Toast.LENGTH_SHORT).show();
            return;
        }

        // Build dialog view programmatically
        LinearLayout dialogLayout = new LinearLayout(this);
        dialogLayout.setOrientation(LinearLayout.VERTICAL);
        dialogLayout.setPadding(24, 24, 24, 24);

        // Title
        TextView title = new TextView(this);
        title.setText("Extracted: " + label);
        title.setTextSize(18f);
        title.setPadding(0, 0, 0, 16);
        dialogLayout.addView(title);

        // Preview image
        ImageView preview = new ImageView(this);
        preview.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        preview.setImageBitmap(matte);
        preview.setBackgroundColor(0xFF888888); // checkerboard-like grey bg to show transparency
        dialogLayout.addView(preview);

        // Save button
        Button btnSave = new Button(this);
        btnSave.setText("Save to Gallery");
        btnSave.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        dialogLayout.addView(btnSave);

        AlertDialog dialog = new AlertDialog.Builder(this)
                .setView(dialogLayout)
                .setNegativeButton("Close", (d, which) -> {
                    // Recycle the matte bitmap when dialog is dismissed
                    MattingHelper.recycleMattingBitmap(matte);
                    d.dismiss();
                })
                .setCancelable(true)
                .create();

        // We need to hold the bitmap reference for the save action
        final Bitmap matteRef = matte;
        btnSave.setOnClickListener(v -> {
            boolean saved = saveBitmapToGallery(matteRef, "seg_" + label + "_" + System.currentTimeMillis());
            Toast.makeText(this, saved ? "Saved to gallery" : "Save failed", Toast.LENGTH_SHORT).show();
            if (saved) {
                MattingHelper.recycleMattingBitmap(matteRef);
                dialog.dismiss();
            }
        });

        dialog.setOnDismissListener(d -> MattingHelper.recycleMattingBitmap(matteRef));
        dialog.show();
    }

    // ==================== Save to Gallery ====================

    /**
     * Save a bitmap to the device gallery using MediaStore (Android 10+) or
     * direct file write (older).
     */
    private boolean saveBitmapToGallery(Bitmap bitmap, String fileName) {
        if (bitmap == null || bitmap.isRecycled()) return false;

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ContentValues values = new ContentValues();
                values.put(MediaStore.Images.Media.DISPLAY_NAME, fileName + ".png");
                values.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
                values.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/SemanticSeg");

                Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
                if (uri != null) {
                    try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                        bitmap.compress(Bitmap.CompressFormat.PNG, 100, out);
                        return true;
                    }
                }
            } else {
                // Legacy: save to external storage
                File dir = new File(Environment.getExternalStoragePublicDirectory(
                        Environment.DIRECTORY_PICTURES), "SemanticSeg");
                if (!dir.exists()) dir.mkdirs();
                File file = new File(dir, fileName + ".png");
                try (FileOutputStream out = new FileOutputStream(file)) {
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, out);
                    // Notify media scanner
                    Intent mediaScan = new Intent(Intent.ACTION_MEDIA_SCANNER_SCAN_FILE);
                    mediaScan.setData(Uri.fromFile(file));
                    sendBroadcast(mediaScan);
                    return true;
                }
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
        return false;
    }

    // ==================== Object stats ====================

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

    // ==================== Lifecycle ====================

    private void recycleCurrentBitmap() {
        if (currentBitmap != null && !currentBitmap.isRecycled()) {
            currentBitmap.recycle();
        }
        currentBitmap = null;
        currentSegResult = null;
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (segmentor != null) segmentor.unload();
        if (inferenceThread != null) inferenceThread.quitSafely();
        recycleCurrentBitmap();
        overlayView.clearCanvas();
    }
}
