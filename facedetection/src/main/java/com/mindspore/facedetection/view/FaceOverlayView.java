package com.mindspore.facedetection.view;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import com.mindspore.facedetection.bean.FaceResultBean;

import java.util.List;

/**
 * Custom overlay view for drawing face detection results:
 * - Colored bounding boxes per face
 * - 5 facial landmark points (eyes, nose, mouth corners)
 * - Connection lines between landmarks
 * - Confidence percentage text
 * - Face count badge
 */
public class FaceOverlayView extends View {

    private List<FaceResultBean> faceResults;
    private float scaleX = 1.0f;
    private float scaleY = 1.0f;
    private int previewWidth;
    private int previewHeight;

    // Distinct colors for up to 6 faces
    private static final int[][] FACE_COLORS = {
        {0,   255, 0  },  // Green
        {255, 128, 0  },  // Orange
        {0,   128, 255},  // Blue
        {255, 0,   128},  // Pink
        {128, 0,   255},  // Purple
        {255, 255, 0  },  // Yellow
    };

    // Landmark connection pairs (indices into landmarks array)
    private static final int[][] KPS_PAIRS = {
        {0, 1},  // Left eye → Right eye
        {0, 2},  // Left eye → Nose
        {1, 2},  // Right eye → Nose
        {2, 3},  // Nose → Left mouth corner
        {2, 4},  // Nose → Right mouth corner
        {3, 4},  // Left mouth → Right mouth
    };

    public FaceOverlayView(Context context) { super(context); init(); }
    public FaceOverlayView(Context context, AttributeSet attrs) { super(context, attrs); init(); }
    public FaceOverlayView(Context context, AttributeSet attrs, int defStyleAttr) { super(context, attrs, defStyleAttr); init(); }

    private void init() {
        setWillNotDraw(false);
    }

    /**
     * Update detection results and trigger redraw
     */
    public void setFaceResults(List<FaceResultBean> results, int previewW, int previewH) {
        this.faceResults = results;
        this.previewWidth = previewW;
        this.previewHeight = previewH;

        // Calculate scale to map preview coordinates to view coordinates
        if (previewW > 0 && previewH > 0) {
            scaleX = (float) getWidth() / previewW;
            scaleY = (float) getHeight() / previewH;
        }

        postInvalidate();
    }

    /**
     * Clear all overlays
     */
    public void clearCanvas() {
        this.faceResults = null;
        postInvalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (faceResults == null || faceResults.isEmpty()) return;

        // Recalculate scale on each draw (view size may have changed)
        if (previewWidth > 0 && previewHeight > 0) {
            scaleX = (float) getWidth() / previewWidth;
            scaleY = (float) getHeight() / previewHeight;
        }

        for (int i = 0; i < faceResults.size(); i++) {
            FaceResultBean face = faceResults.get(i);
            int[] color = FACE_COLORS[i % FACE_COLORS.length];
            int faceColor = Color.argb(200, color[0], color[1], color[2]);

            drawBoundingBox(canvas, face, faceColor);
            drawLandmarkPoints(canvas, face, faceColor);
            drawLandmarkConnections(canvas, face, faceColor);
            drawScoreLabel(canvas, face, faceColor);
        }
    }

    private void drawBoundingBox(Canvas canvas, FaceResultBean face, int color) {
        Paint paint = new Paint();
        paint.setColor(color);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(4f);
        paint.setAntiAlias(true);

        float left   = face.left   * scaleX;
        float top    = face.top    * scaleY;
        float right  = face.right  * scaleX;
        float bottom = face.bottom * scaleY;

        canvas.drawRect(left, top, right, bottom, paint);

        // Draw corner accents
        float cornerLen = Math.min((right - left) * 0.2f, 40f);
        paint.setStrokeWidth(8f);
        // Top-left
        canvas.drawLine(left, top + cornerLen, left, top, paint);
        canvas.drawLine(left, top, left + cornerLen, top, paint);
        // Top-right
        canvas.drawLine(right - cornerLen, top, right, top, paint);
        canvas.drawLine(right, top, right, top + cornerLen, paint);
        // Bottom-left
        canvas.drawLine(left, bottom - cornerLen, left, bottom, paint);
        canvas.drawLine(left, bottom, left + cornerLen, bottom, paint);
        // Bottom-right
        canvas.drawLine(right - cornerLen, bottom, right, bottom, paint);
        canvas.drawLine(right, bottom, right, bottom - cornerLen, paint);
    }

    private void drawLandmarkPoints(Canvas canvas, FaceResultBean face, int color) {
        Paint outerPaint = new Paint();
        outerPaint.setColor(color);
        outerPaint.setStyle(Paint.Style.FILL);
        outerPaint.setAntiAlias(true);

        Paint innerPaint = new Paint();
        innerPaint.setColor(Color.WHITE);
        innerPaint.setStyle(Paint.Style.FILL);
        innerPaint.setAntiAlias(true);

        float radius = 9f;
        for (int i = 0; i < 5; i++) {
            float x = face.landmarks[i * 2]     * scaleX;
            float y = face.landmarks[i * 2 + 1] * scaleY;

            canvas.drawCircle(x, y, radius, outerPaint);
            canvas.drawCircle(x, y, radius * 0.4f, innerPaint);
        }
    }

    private void drawLandmarkConnections(Canvas canvas, FaceResultBean face, int color) {
        Paint paint = new Paint();
        paint.setColor(color);
        paint.setStrokeWidth(3f);
        paint.setStyle(Paint.Style.STROKE);
        paint.setAntiAlias(true);
        paint.setAlpha(120);

        for (int[] pair : KPS_PAIRS) {
            float x1 = face.landmarks[pair[0] * 2]     * scaleX;
            float y1 = face.landmarks[pair[0] * 2 + 1] * scaleY;
            float x2 = face.landmarks[pair[1] * 2]     * scaleX;
            float y2 = face.landmarks[pair[1] * 2 + 1] * scaleY;
            canvas.drawLine(x1, y1, x2, y2, paint);
        }
    }

    private void drawScoreLabel(Canvas canvas, FaceResultBean face, int color) {
        Paint bgPaint = new Paint();
        bgPaint.setColor(color);
        bgPaint.setStyle(Paint.Style.FILL);
        bgPaint.setAlpha(180);

        Paint textPaint = new Paint();
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(32f);
        textPaint.setAntiAlias(true);
        textPaint.setFakeBoldText(true);

        String label = String.format("%.0f%%", face.score * 100);
        float textWidth = textPaint.measureText(label);

        float x = face.left * scaleX;
        float y = face.top * scaleY - 10;

        RectF bgRect = new RectF(x - 4, y - 36, x + textWidth + 8, y + 2);
        canvas.drawRoundRect(bgRect, 6, 6, bgPaint);
        canvas.drawText(label, x, y - 6, textPaint);
    }
}
