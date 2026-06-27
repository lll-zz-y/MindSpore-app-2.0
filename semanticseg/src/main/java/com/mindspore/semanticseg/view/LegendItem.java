package com.mindspore.semanticseg.view;

/**
 * Data class representing one entry in the segmentation legend.
 * Used for hit-testing when the user taps a legend item.
 */
public class LegendItem {
    /** PASCAL VOC class index (0–20). */
    public final int classId;

    /** Short display label, e.g. "Person". */
    public final String label;

    /** RGB color array, length 3. */
    public final int[] color;

    /** Pixel coverage percentage [0, 100], or -1 if not computed. */
    public float percent;

    /** Connected-component object count, or 0 if not applicable. */
    public int objectCount;

    /** On-screen bounding rect of this legend entry (set during onDraw). */
    public float drawLeft;
    public float drawTop;
    public float drawRight;
    public float drawBottom;

    public LegendItem(int classId, String label, int[] color) {
        this.classId = classId;
        this.label = label;
        this.color = color;
        this.percent = -1f;
        this.objectCount = 0;
    }

    public boolean hitTest(float x, float y) {
        return x >= drawLeft && x <= drawRight && y >= drawTop && y <= drawBottom;
    }
}
