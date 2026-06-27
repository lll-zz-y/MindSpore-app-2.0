/**
 * Face Detection JNI implementation for CenterFace model
 */

#ifndef FACEDETECTNETNATIVE_H
#define FACEDETECTNETNATIVE_H

#include <jni.h>
#include <vector>
#include <string>

struct FaceBox {
    float score;
    float x1, y1, x2, y2;
    float kps[10];  // 5 keypoints (x,y)
};

// Forward declaration
class MSNetWork;

// Preprocessing: Bitmap -> float array
bool BitmapToInputBuffer(JNIEnv *env, jobject bitmap, float *inputData,
                          int inputWidth, int inputHeight);

// Post-processing: decode CenterFace outputs
std::vector<FaceBox> CenterFacePostProcess(
    float *hm, float *wh, float *off, float *kps,
    int featH, int featW,int inputWidth, int inputHeight,
    float threshold, float nmsThreshold);

// NMS implementation
std::vector<FaceBox> NMS(const std::vector<FaceBox> &boxes, float iouThreshold);

// Format results to string for Java
std::string FormatFaceResults(const std::vector<FaceBox> &faces);

extern "C" {
JNIEXPORT jlong JNICALL
Java_com_mindspore_facedetection_help_FaceDetectMobile_loadModel(
    JNIEnv *env, jclass clazz, jobject assetManager, jobject modelBuffer, jint numThread);

JNIEXPORT jstring JNICALL
Java_com_mindspore_facedetection_help_FaceDetectMobile_runNet(
    JNIEnv *env, jclass clazz, jlong netEnv, jobject bitmap);

JNIEXPORT void JNICALL
Java_com_mindspore_facedetection_help_FaceDetectMobile_unloadModel(
    JNIEnv *env, jclass clazz, jlong netEnv);
}

#endif
