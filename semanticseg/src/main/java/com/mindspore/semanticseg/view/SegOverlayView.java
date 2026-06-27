package com.mindspore.semanticseg.view;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import com.mindspore.semanticseg.help.ConnectedComponentHelper;
import com.mindspore.semanticseg.help.Segmentor;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Overlay view for DeepLabV3 semantic segmentation results.
 *
 * <p>Supports three display modes:
 * <ul>
 *   <li>{@link ViewMode#OVERLAY} — original + semi-transparent color mask (default)</li>
 *   <li>{@link ViewMode#SIDE_BY_SIDE} — left half original, right half mask only</li>
 *   <li>{@link ViewMode#MASK_ONLY} — pure color segmentation mask</li>
 * </ul>
 *
 * <p>Legend entries are touchable — tapping a category fires
 * {@link OnCategoryClickListener}.
 */
public class SegOverlayView extends View {

    // ==================== PASCAL VOC 21-class palette (public for external use) ====================

    public static final int[][] VOC_COLORS = {
        {0,   0,   0  },   // 0:  background
        {128, 0,   0  },   // 1:  aeroplane
        {0,   128, 0  },   // 2:  bicycle
        {128, 128, 0  },   // 3:  bird
        {0,   0,   128},   // 4:  boat
        {128, 0,   128},   // 5:  bottle
        {0,   128, 128},   // 6:  bus
        {128, 128, 128},   // 7:  car
        {64,  0,   0  },   // 8:  cat
        {192, 0,   0  },   // 9:  chair
        {64,  128, 0  },   // 10: cow
        {192, 128, 0  },   // 11: dining table
        {64,  0,   128},   // 12: dog
        {192, 0,   128},   // 13: horse
        {64,  128, 128},   // 14: motorbike
        {192, 128, 128},   // 15: person
        {0,   64,  0  },   // 16: potted plant
        {128, 64,  0  },   // 17: sheep
        {0,   192, 0  },   // 18: sofa
        {128, 192, 0  },   // 19: train
        {0,   64,  128},   // 20: TV/monitor
    };

    public static final String[] VOC_LABELS = {
        "BG", "Plane", "Bike", "Bird", "Boat",
        "Bottle", "Bus", "Car", "Cat", "Chair",
        "Cow", "Table", "Dog", "Horse", "Moto",
        "Person", "Plant", "Sheep", "Sofa", "Train", "TV"
    };

    /** Classes eligible for connected-component object counting. */
    private static final int[] COUNTING_CLASSES = {7, 15}; // car, person

    // ==================== State ====================

    private Bitmap segMaskBitmap;
    private Bitmap originalBitmap;       // held for SIDE_BY_SIDE mode
    private int previewWidth;
    private int previewHeight;
    private int[] classPixelCounts = new int[VOC_COLORS.length];
    private int totalPixelCount;

    private ViewMode viewMode = ViewMode.OVERLAY;

    private Segmentor.SegResult cachedResult; // kept for re-analysis on mode switch

    // Legend
    private final List<LegendItem> legendItems = new ArrayList<>();
    private final Paint maskPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint opaqueMaskPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint dividerPaint = new Paint();

    // Object counts per class (classId → count)
    private final int[] objectCounts = new int[VOC_COLORS.length];

    // ==================== Callback ====================

    /** Listener for category taps in the legend. */
    public interface OnCategoryClickListener {
        /**
         * Called when the user taps a legend entry.
         * @param classId  PASCAL VOC class index (0–20)
         * @param label    class label string
         */
        void onCategoryClick(int classId, String label);
    }

    private OnCategoryClickListener categoryClickListener;

    // ==================== Constructors ====================

    public SegOverlayView(Context context) { super(context); init(); }
    public SegOverlayView(Context context, AttributeSet attrs) { super(context, attrs); init(); }
    public SegOverlayView(Context context, AttributeSet attrs, int defStyle) { super(context, attrs, defStyle); init(); }

    private void init() {
        setWillNotDraw(false);
        setClickable(true);
    }

    // ==================== Public API ====================

    public void setOnCategoryClickListener(OnCategoryClickListener listener) {
        this.categoryClickListener = listener;
    }

    public ViewMode getViewMode() { return viewMode; }

    /**
     * Switch display mode. Triggers a redraw.
     */
    public void setViewMode(ViewMode mode) {
        if (mode != null && mode != this.viewMode) {
            this.viewMode = mode;
            postInvalidate();
        }
    }

    /**
     * Cycle to the next view mode (OVERLAY → SIDE_BY_SIDE → MASK_ONLY → OVERLAY).
     */
    public void toggleViewMode() {
        setViewMode(viewMode.next());
    }

    /**
     * Set the original input image. Required for SIDE_BY_SIDE mode.
     * The caller should recycle the previous bitmap if it owns it.
     */
    public void setOriginalBitmap(Bitmap original) {
        this.originalBitmap = original;
    }

    /**
     * Update segmentation result. Builds the mask bitmap, computes
     * connected components for counting-relevant classes, and builds
     * the legend item list.
     */
    public void setSegResult(Segmentor.SegResult result, int previewW, int previewH) {
        this.previewWidth = previewW;
        this.previewHeight = previewH;
        this.cachedResult = result;

        // Recycle old mask bitmap to prevent memory leak
        if (segMaskBitmap != null && !segMaskBitmap.isRecycled()) {
            segMaskBitmap.recycle();
            segMaskBitmap = null;
        }

        if (result != null && result.classIndices != null) {
            segMaskBitmap = buildMaskBitmap(result);
            // Connected-component counting for person & car
            computeObjectCounts(result);
        } else {
            segMaskBitmap = null;
            classPixelCounts = new int[VOC_COLORS.length];
            totalPixelCount = 0;
            legendItems.clear();
            for (int i = 0; i < objectCounts.length; i++) objectCounts[i] = 0;
        }

        buildLegendItems();
        postInvalidate();
    }

    public void clearCanvas() {
        if (segMaskBitmap != null && !segMaskBitmap.isRecycled()) {
            segMaskBitmap.recycle();
        }
        segMaskBitmap = null;
        cachedResult = null;
        originalBitmap = null;
        classPixelCounts = new int[VOC_COLORS.length];
        totalPixelCount = 0;
        legendItems.clear();
        for (int i = 0; i < objectCounts.length; i++) objectCounts[i] = 0;
        ConnectedComponentHelper.clearCache();
        postInvalidate();
    }

    // ==================== Mask construction ====================

    private Bitmap buildMaskBitmap(Segmentor.SegResult result) {
        int w = result.width;
        int h = result.height;
        if (w <= 0 || h <= 0 || result.classIndices.length < w * h) {
            return null;
        }
        int totalPx = w * h;
        int[] pixels = new int[totalPx];
        int[] counts = new int[VOC_COLORS.length];

        for (int i = 0; i < totalPx; i++) {
            int cls = result.classIndices[i] & 0xFF;
            if (cls >= 0 && cls < VOC_COLORS.length && cls > 0) {
                int[] c = VOC_COLORS[cls];
                pixels[i] = Color.argb(140, c[0], c[1], c[2]);
                counts[cls]++;
            } else {
                pixels[i] = Color.TRANSPARENT;
                if (cls == 0) counts[0]++;
            }
        }
        classPixelCounts = counts;
        totalPixelCount = totalPx;

        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bmp.setPixels(pixels, 0, w, 0, 0, w, h);
        return bmp;
    }

    // ==================== Connected components ====================

    private void computeObjectCounts(Segmentor.SegResult result) {
        for (int cls : COUNTING_CLASSES) {
            objectCounts[cls] = ConnectedComponentHelper.countObjects(
                    result.classIndices, result.width, result.height, cls);
        }
    }

    /** Get the object count for a class (0 if not computed). */
    public int getObjectCount(int classId) {
        if (classId < 0 || classId >= objectCounts.length) return 0;
        return objectCounts[classId];
    }

    // ==================== Legend building ====================

    private void buildLegendItems() {
        legendItems.clear();
        if (totalPixelCount == 0) return;

        // Show top 6 classes by pixel count
        boolean[] used = new boolean[VOC_COLORS.length];
        for (int rank = 0; rank < 6; rank++) {
            int bestClass = -1;
            int bestCount = 0;
            for (int cls = 1; cls < classPixelCounts.length; cls++) {
                if (!used[cls] && classPixelCounts[cls] > bestCount) {
                    bestClass = cls;
                    bestCount = classPixelCounts[cls];
                }
            }
            if (bestClass < 0 || bestCount < totalPixelCount * 0.005f) break;

            used[bestClass] = true;
            LegendItem item = new LegendItem(bestClass, VOC_LABELS[bestClass], VOC_COLORS[bestClass]);
            item.percent = bestCount * 100f / totalPixelCount;
            item.objectCount = objectCounts[bestClass];
            legendItems.add(item);
        }
    }

    // ==================== Drawing ====================

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (segMaskBitmap == null || previewWidth <= 0 || previewHeight <= 0) return;

        int viewW = getWidth();
        int viewH = getHeight();
        RectF dest = getFitCenterRect(previewWidth, previewHeight, viewW, viewH);

        switch (viewMode) {
            case OVERLAY:
                drawOverlay(canvas, dest);
                break;
            case SIDE_BY_SIDE:
                drawSideBySide(canvas, dest);
                break;
            case MASK_ONLY:
                drawMaskOnly(canvas, dest);
                break;
        }

        // Legend always drawn on top in all modes
        drawLegend(canvas);
    }

    /** Mode A: original image with semi-transparent mask overlay. */
    private void drawOverlay(Canvas canvas, RectF dest) {
        // Original image is drawn by the ImageView behind us, so just draw the mask
        canvas.drawBitmap(segMaskBitmap, null, dest, maskPaint);
    }

    /** Mode B: left half = original, right half = mask only. */
    private void drawSideBySide(Canvas canvas, RectF dest) {
        int midX = getWidth() / 2;

        // --- Left half: original image ---
        canvas.save();
        canvas.clipRect(0, 0, midX, getHeight());
        if (originalBitmap != null && !originalBitmap.isRecycled()) {
            // Draw original bitmap directly on the left side
            canvas.drawBitmap(originalBitmap, null, dest, null);
        }
        canvas.restore();

        // --- Right half: mask ---
        canvas.save();
        canvas.clipRect(midX, 0, getWidth(), getHeight());
        canvas.drawBitmap(segMaskBitmap, null, dest, opaqueMaskPaint);
        canvas.restore();

        // Divider line
        dividerPaint.setColor(Color.WHITE);
        dividerPaint.setStrokeWidth(2f);
        canvas.drawLine(midX, 0, midX, getHeight(), dividerPaint);
    }

    /** Mode C: pure color mask, no original image showing through. */
    private void drawMaskOnly(Canvas canvas, RectF dest) {
        // Fill background black so no original image is visible
        canvas.drawColor(Color.BLACK);
        // Draw mask using shared opaque paint
        canvas.drawBitmap(segMaskBitmap, null, dest, opaqueMaskPaint);
    }

    // ==================== Legend drawing ====================

    private void drawLegend(Canvas canvas) {
        if (legendItems.isEmpty()) return;

        Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        textPaint.setTextSize(22f);
        textPaint.setColor(Color.WHITE);
        textPaint.setShadowLayer(2, 1, 1, Color.BLACK);

        float x = 16;
        float y = 50;
        float rowHeight = 28f;
        float swatchW = 24f;
        float swatchH = 20f;
        float swatchTopOffset = 16f;
        float textX = x + swatchW + 6f;

        // Semi-transparent background for legend area
        Paint bgPaint = new Paint();
        bgPaint.setColor(Color.argb(120, 0, 0, 0));
        float bgLeft = x - 4;
        float bgTop = y - swatchTopOffset - 4;
        float bgRight = x + 240;
        float bgBottom = y + legendItems.size() * rowHeight + 4;
        canvas.drawRoundRect(bgLeft, bgTop, bgRight, bgBottom, 8, 8, bgPaint);

        for (LegendItem item : legendItems) {
            // Color swatch
            Paint swatch = new Paint();
            swatch.setColor(Color.rgb(item.color[0], item.color[1], item.color[2]));
            swatch.setStyle(Paint.Style.FILL);
            float swatchTop = y - swatchTopOffset;
            canvas.drawRect(x, swatchTop, x + swatchW, swatchTop + swatchH, swatch);

            // Label + percentage [+ object count]
            StringBuilder labelText = new StringBuilder();
            labelText.append(item.label);
            if (item.percent >= 0) {
                labelText.append(' ').append(String.format(Locale.US, "%.1f%%", item.percent));
            }
            if (item.objectCount > 0) {
                labelText.append(" [").append(item.objectCount).append(']');
            }
            canvas.drawText(labelText.toString(), textX, y, textPaint);

            // Store hit-test rect
            item.drawLeft = x;
            item.drawTop = swatchTop;
            item.drawRight = bgRight;
            item.drawBottom = swatchTop + swatchH;

            y += rowHeight;
        }
    }

    // ==================== Touch handling ====================

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (event.getAction() == MotionEvent.ACTION_DOWN && categoryClickListener != null) {
            float tx = event.getX();
            float ty = event.getY();
            for (LegendItem item : legendItems) {
                if (item.hitTest(tx, ty)) {
                    categoryClickListener.onCategoryClick(item.classId, item.label);
                    return true;
                }
            }
        }
        return super.onTouchEvent(event);
    }

    // ==================== Geometry ====================

    private RectF getFitCenterRect(int contentW, int contentH, int viewW, int viewH) {
        float scale = Math.min((float) viewW / contentW, (float) viewH / contentH);
        float drawW = contentW * scale;
        float drawH = contentH * scale;
        float left = (viewW - drawW) * 0.5f;
        float top = (viewH - drawH) * 0.5f;
        return new RectF(left, top, left + drawW, top + drawH);
    }
}
