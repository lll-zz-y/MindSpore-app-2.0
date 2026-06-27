package com.mindspore.semanticseg.help;

import android.graphics.Bitmap;
import android.graphics.Color;

/**
 * Single-class matting helper — extracts all pixels of a specified class
 * from the semantic segmentation result, producing a transparent-background PNG.
 *
 * <p>Usage:
 * <pre>{@code
 *   Bitmap matte = MattingHelper.extractClassPixels(segResult, originalBitmap, classId);
 *   // ... use matte ...
 *   MattingHelper.recycleMattingBitmap(matte);
 * }</pre>
 *
 * <p>Design: stateless, no dependency on inference pipeline.
 */
public final class MattingHelper {

    private MattingHelper() {
        throw new UnsupportedOperationException("utility class — do not instantiate");
    }

    /**
     * Extract pixels belonging to {@code targetClassId} from the segmentation result.
     * <p>
     * Pixels matching the class keep the original image color; all other pixels
     * become TRANSPARENT. The output bitmap has the same dimensions as the
     * <em>original</em> image.
     * <p>
     * If the mask resolution differs from the original image resolution,
     * the class mask is nearest-neighbour scaled to match the original
     * before extraction — guaranteeing correct coordinate mapping and
     * avoiding cropping misalignment / edge distortion.
     *
     * @param result    segmentation output (class indices per pixel)
     * @param original  the original input image
     * @param targetClassId class ID to extract (1..20 for PASCAL VOC)
     * @return ARGB_8888 bitmap with transparent background (same size as original),
     *         or null on invalid input
     */
    public static Bitmap extractClassPixels(Segmentor.SegResult result,
                                            Bitmap original,
                                            int targetClassId) {
        if (result == null || result.classIndices == null || original == null) return null;
        int maskW = result.width;
        int maskH = result.height;
        int maskPixels = maskW * maskH;
        if (maskW <= 0 || maskH <= 0 || result.classIndices.length < maskPixels) return null;

        int origW = original.getWidth();
        int origH = original.getHeight();
        if (origW <= 0 || origH <= 0) return null;

        // --- Step 1: build binary mask at model-output resolution ---
        byte[] binary = new byte[maskPixels];
        byte[] indices = result.classIndices;
        for (int i = 0; i < maskPixels; i++) {
            binary[i] = (byte) (((indices[i] & 0xFF) == targetClassId) ? 1 : 0);
        }

        // --- Step 2: scale binary mask to original dimensions if needed ---
        byte[] scaledBinary;
        int outW, outH;
        if (maskW == origW && maskH == origH) {
            scaledBinary = binary;
            outW = origW;
            outH = origH;
        } else {
            scaledBinary = scaleBinaryNearest(binary, maskW, maskH, origW, origH);
            outW = origW;
            outH = origH;
        }
        int totalOut = outW * outH;

        // --- Step 3: read original image pixels ---
        Bitmap src;
        if (original.getConfig() != Bitmap.Config.ARGB_8888) {
            src = original.copy(Bitmap.Config.ARGB_8888, false);
        } else {
            src = original;
        }
        boolean copied = (src != original);

        int[] srcPixels = new int[totalOut];
        src.getPixels(srcPixels, 0, outW, 0, 0, outW, outH);

        // --- Step 4: compose output ---
        int[] outPixels = new int[totalOut];
        for (int i = 0; i < totalOut; i++) {
            if (scaledBinary[i] != 0) {
                // Keep original color, ensure fully opaque
                outPixels[i] = srcPixels[i] | 0xFF000000;
            } else {
                outPixels[i] = Color.TRANSPARENT;
            }
        }

        if (copied && !src.isRecycled()) {
            src.recycle();
        }

        Bitmap matte = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888);
        matte.setPixels(outPixels, 0, outW, 0, 0, outW, outH);
        return matte;
    }

    /**
     * Nearest-neighbour scale a binary byte mask.
     */
    private static byte[] scaleBinaryNearest(byte[] src, int srcW, int srcH, int dstW, int dstH) {
        byte[] dst = new byte[dstW * dstH];
        float scaleX = (float) srcW / dstW;
        float scaleY = (float) srcH / dstH;
        for (int dy = 0; dy < dstH; dy++) {
            int sy = (int) (dy * scaleY);
            if (sy >= srcH) sy = srcH - 1;
            int dstRow = dy * dstW;
            int srcRow = sy * srcW;
            for (int dx = 0; dx < dstW; dx++) {
                int sx = (int) (dx * scaleX);
                if (sx >= srcW) sx = srcW - 1;
                dst[dstRow + dx] = src[srcRow + sx];
            }
        }
        return dst;
    }

    /**
     * Extract pixels without requiring the original image.
     * The output uses the PASCAL VOC color palette for the target class
     * (opaque) with transparent background.
     *
     * @param result        segmentation output
     * @param targetClassId class ID to extract
     * @param palette       21-entry RGB color palette (index → int[3])
     * @return ARGB_8888 bitmap with transparent background, or null on invalid input
     */
    public static Bitmap extractClassPixelsColored(Segmentor.SegResult result,
                                                   int targetClassId,
                                                   int[][] palette) {
        if (result == null || result.classIndices == null || palette == null) return null;
        if (targetClassId < 0 || targetClassId >= palette.length) return null;
        int w = result.width;
        int h = result.height;
        int totalPixels = w * h;
        if (w <= 0 || h <= 0 || result.classIndices.length < totalPixels) return null;

        int[] outPixels = new int[totalPixels];
        byte[] indices = result.classIndices;
        int[] color = palette[targetClassId];

        for (int i = 0; i < totalPixels; i++) {
            int cls = indices[i] & 0xFF;
            if (cls == targetClassId) {
                outPixels[i] = Color.argb(255, color[0], color[1], color[2]);
            } else {
                outPixels[i] = Color.TRANSPARENT;
            }
        }

        Bitmap matte = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        matte.setPixels(outPixels, 0, w, 0, 0, w, h);
        return matte;
    }

    /**
     * Safely recycle a matting result bitmap.
     * Call this after the bitmap has been saved/displayed to free native memory.
     */
    public static void recycleMattingBitmap(Bitmap matte) {
        if (matte != null && !matte.isRecycled()) {
            matte.recycle();
        }
    }

    /**
     * Check whether any pixel of the target class exists in the segmentation result.
     */
    public static boolean hasClassPixels(Segmentor.SegResult result, int targetClassId) {
        if (result == null || result.classIndices == null) return false;
        for (byte b : result.classIndices) {
            if ((b & 0xFF) == targetClassId) return true;
        }
        return false;
    }
}
