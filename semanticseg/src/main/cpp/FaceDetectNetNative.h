/**
 * DeepLabV3 Semantic Segmentation JNI
 */

#ifndef FACEDETECTNETNATIVE_H
#define FACEDETECTNETNATIVE_H

#include <jni.h>
#include <cstdint>
#include <vector>

struct SegResult {
    int outW, outH;
    std::vector<uint8_t> classIndices;
    std::vector<float> classPercentages;
};

extern "C" {
JNIEXPORT jlong JNICALL
Java_com_mindspore_semanticseg_help_Segmentor_loadModel(
    JNIEnv *env, jclass clazz, jobject assetManager, jobject modelBuffer, jint numThread);

JNIEXPORT jbyteArray JNICALL
Java_com_mindspore_semanticseg_help_Segmentor_runNet(
    JNIEnv *env, jclass clazz, jlong netEnv, jobject bitmap, jintArray outDims);

JNIEXPORT void JNICALL
Java_com_mindspore_semanticseg_help_Segmentor_unloadModel(
    JNIEnv *env, jclass clazz, jlong netEnv);
}

#endif
