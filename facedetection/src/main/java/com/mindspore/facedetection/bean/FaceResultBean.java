package com.mindspore.facedetection.bean;

import java.util.ArrayList;
import java.util.List;

/**
 * Face detection result with bounding box and 5 facial landmarks
 */
public class FaceResultBean {
    public float score;
    public float left, top, right, bottom;
    public float[] landmarks; // 10 floats: 5 keypoints (x,y)

    /**
     * Parse C++ result string
     * Format: "score_x1_y1_x2_y2_lm0x_lm0y_..._lm4x_lm4y;..."
     */
    public static List<FaceResultBean> parse(String result) {
        List<FaceResultBean> list = new ArrayList<>();
        if (result == null || result.isEmpty()) return list;

        String[] faces = result.split(";");
        for (String faceStr : faces) {
            if (faceStr.isEmpty()) continue;
            String[] parts = faceStr.split("_");
            if (parts.length < 15) continue; // 1 score + 4 box + 10 landmarks = 15

            FaceResultBean bean = new FaceResultBean();
            try {
                bean.score  = Float.parseFloat(parts[0]);
                bean.left   = Float.parseFloat(parts[1]);
                bean.top    = Float.parseFloat(parts[2]);
                bean.right  = Float.parseFloat(parts[3]);
                bean.bottom = Float.parseFloat(parts[4]);

                bean.landmarks = new float[10];
                for (int i = 0; i < 10; i++) {
                    bean.landmarks[i] = Float.parseFloat(parts[5 + i]);
                }
                list.add(bean);
            } catch (NumberFormatException e) {
                // skip malformed entry
            }
        }
        return list;
    }
}
