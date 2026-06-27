package com.mindspore.semanticseg.view;

/**
 * Display modes for the segmentation overlay view.
 */
public enum ViewMode {
    /** Original image with semi-transparent color mask overlay (default). */
    OVERLAY,

    /** Left half = original image, right half = segmentation mask only. */
    SIDE_BY_SIDE,

    /** Pure color mask only, no original image underneath. */
    MASK_ONLY;

    /** Cycle to the next mode. */
    public ViewMode next() {
        ViewMode[] values = values();
        return values[(ordinal() + 1) % values.length];
    }
}
