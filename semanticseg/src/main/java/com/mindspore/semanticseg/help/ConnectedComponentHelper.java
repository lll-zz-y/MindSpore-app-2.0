package com.mindspore.semanticseg.help;

import android.graphics.Rect;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Queue;

/**
 * Connected-component analysis on semantic segmentation class masks.
 *
 * <p>Pipeline per class:
 * <ol>
 *   <li>Binarize: pixel == targetClassId → 1, else 0</li>
 *   <li>Morphological opening (3×3 erode → 3×3 dilate) to suppress salt & pepper noise</li>
 *   <li>BFS 8-connected component labeling</li>
 *   <li>Filter components smaller than {@code minArea} (default 25 px)</li>
 *   <li>Count remaining components = object instances</li>
 * </ol>
 *
 * <p>Results are cached per (width, height, classId, checksum) key to avoid
 * recomputation on identical masks (e.g. paused camera frames).
 */
public final class ConnectedComponentHelper {

    private ConnectedComponentHelper() {
        throw new UnsupportedOperationException("utility class — do not instantiate");
    }

    /** Minimum connected-component area in pixels. Components below this are noise. */
    public static final int DEFAULT_MIN_AREA = 25;

    /** Morphological kernel radius. */
    private static final int KERNEL_R = 1; // 3×3 window

    // --- Cache ---
    private static final int MAX_CACHE_SIZE = 16;
    private static final Map<String, CachedResult> cache = new HashMap<>();

    // --- Public types ---

    /** Result of connected-component analysis for one class. */
    public static class CcResult {
        /** Number of valid object instances found. */
        public final int count;
        /** Bounding boxes of each component (in mask coordinates). */
        public final List<Rect> boundingBoxes;

        CcResult(int count, List<Rect> boundingBoxes) {
            this.count = count;
            this.boundingBoxes = boundingBoxes;
        }
    }

    // --- Public API ---

    /**
     * Count objects of a specific class in the segmentation mask.
     *
     * @param classIndices raw byte array from {@link Segmentor.SegResult}
     * @param width        mask width
     * @param height       mask height
     * @param classId      target class (e.g. 15 = person, 7 = car)
     * @return number of valid connected components
     */
    public static int countObjects(byte[] classIndices, int width, int height, int classId) {
        CcResult result = analyze(classIndices, width, height, classId, DEFAULT_MIN_AREA);
        return result == null ? 0 : result.count;
    }

    /**
     * Full analysis: count + bounding boxes.
     */
    public static CcResult analyze(byte[] classIndices, int width, int height,
                                   int classId, int minArea) {
        if (classIndices == null || width <= 0 || height <= 0) return null;
        int totalPx = width * height;
        if (classIndices.length < totalPx) return null;

        // --- Cache lookup ---
        String cacheKey = buildCacheKey(classIndices, width, height, classId, minArea);
        synchronized (cache) {
            CachedResult cached = cache.get(cacheKey);
            if (cached != null) return cached.result;
        }

        // --- Step 1: Binarize ---
        byte[] binary = new byte[totalPx];
        for (int i = 0; i < totalPx; i++) {
            binary[i] = (byte) (((classIndices[i] & 0xFF) == classId) ? 1 : 0);
        }

        // --- Step 2: Morphological opening (erode + dilate) ---
        byte[] eroded = erode3x3(binary, width, height);
        byte[] opened = dilate3x3(eroded, width, height);

        // --- Step 3: BFS 8-connected component labeling ---
        int[] labels = new int[totalPx]; // 0 = unvisited background, >0 = component id
        int nextLabel = 0;
        List<Integer> componentSizes = new ArrayList<>();
        List<Rect> boundingBoxes = new ArrayList<>();

        // 8-connectivity offsets for (dx, dy)
        int[] dx8 = {-1, 0, 1, -1, 1, -1, 0, 1};
        int[] dy8 = {-1, -1, -1, 0, 0, 1, 1, 1};

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int idx = y * width + x;
                if (opened[idx] == 0 || labels[idx] != 0) continue;

                // New component seed
                nextLabel++;
                int minX = x, maxX = x, minY = y, maxY = y;
                int compSize = 0;

                Queue<Integer> queue = new ArrayDeque<>();
                queue.add(idx);
                labels[idx] = nextLabel;

                while (!queue.isEmpty()) {
                    int cur = queue.poll();
                    compSize++;
                    int cx = cur % width;
                    int cy = cur / width;

                    if (cx < minX) minX = cx;
                    if (cx > maxX) maxX = cx;
                    if (cy < minY) minY = cy;
                    if (cy > maxY) maxY = cy;

                    for (int d = 0; d < 8; d++) {
                        int nx = cx + dx8[d];
                        int ny = cy + dy8[d];
                        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
                        int nidx = ny * width + nx;
                        if (opened[nidx] != 0 && labels[nidx] == 0) {
                            labels[nidx] = nextLabel;
                            queue.add(nidx);
                        }
                    }
                }

                // --- Step 4: Filter by min area ---
                if (compSize >= minArea) {
                    componentSizes.add(compSize);
                    boundingBoxes.add(new Rect(minX, minY, maxX + 1, maxY + 1));
                }
            }
        }

        CcResult result = new CcResult(boundingBoxes.size(), boundingBoxes);

        // --- Store in cache ---
        synchronized (cache) {
            if (cache.size() >= MAX_CACHE_SIZE) {
                // Evict oldest entry (simple FIFO)
                String firstKey = cache.keySet().iterator().next();
                cache.remove(firstKey);
            }
            cache.put(cacheKey, new CachedResult(result));
        }

        return result;
    }

    /**
     * Clear the analysis cache. Call when switching to a completely new image
     * to free memory.
     */
    public static void clearCache() {
        synchronized (cache) {
            cache.clear();
        }
    }

    // --- Morphological ops ---

    /** 3×3 erosion: a foreground pixel survives only if ALL 8 neighbours are foreground. */
    private static byte[] erode3x3(byte[] src, int w, int h) {
        byte[] dst = new byte[src.length];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                if (src[idx] == 0) {
                    dst[idx] = 0;
                    continue;
                }
                boolean allFg = true;
                for (int dy = -KERNEL_R; dy <= KERNEL_R && allFg; dy++) {
                    for (int dx = -KERNEL_R; dx <= KERNEL_R && allFg; dx++) {
                        int nx = x + dx;
                        int ny = y + dy;
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                            allFg = false; // edge → erode away
                            break;
                        }
                        if (src[ny * w + nx] == 0) {
                            allFg = false;
                        }
                    }
                }
                dst[idx] = allFg ? (byte) 1 : 0;
            }
        }
        return dst;
    }

    /** 3×3 dilation: a background pixel becomes foreground if ANY 8 neighbours are foreground. */
    private static byte[] dilate3x3(byte[] src, int w, int h) {
        byte[] dst = new byte[src.length];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                if (src[idx] != 0) {
                    dst[idx] = 1;
                    continue;
                }
                boolean anyFg = false;
                for (int dy = -KERNEL_R; dy <= KERNEL_R && !anyFg; dy++) {
                    for (int dx = -KERNEL_R; dx <= KERNEL_R && !anyFg; dx++) {
                        int nx = x + dx;
                        int ny = y + dy;
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        if (src[ny * w + nx] != 0) {
                            anyFg = true;
                        }
                    }
                }
                dst[idx] = anyFg ? (byte) 1 : 0;
            }
        }
        return dst;
    }

    // --- Cache internals ---

    private static String buildCacheKey(byte[] classIndices, int w, int h, int classId, int minArea) {
        // Simple checksum: sum first 256 samples + a few strategic positions
        int checksum = 0;
        int len = classIndices.length;
        int step = Math.max(1, len / 256);
        for (int i = 0; i < len; i += step) {
            checksum += (classIndices[i] & 0xFF);
        }
        // Also sample last row and column
        for (int x = 0; x < w; x++) {
            checksum += (classIndices[(h - 1) * w + x] & 0xFF);
        }
        for (int y = 0; y < h; y++) {
            checksum += (classIndices[y * w + (w - 1)] & 0xFF);
        }
        return String.format(Locale.US, "%d_%d_%d_%d_%08X", w, h, classId, minArea, checksum);
    }

    private static class CachedResult {
        final CcResult result;
        CachedResult(CcResult result) { this.result = result; }
    }
}
