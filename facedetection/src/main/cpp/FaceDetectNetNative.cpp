/**
 * Face Detection JNI — CenterFace model inference and post-processing
 */

#include "FaceDetectNetNative.h"
#include "MSNetWork.h"
#include <android/log.h>
#include <android/bitmap.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <sstream>
#include <context.h>
#include <lite_session.h>
#include <model.h>
#include <errorcode.h>

#define TAG "FaceDetectJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static const float MEAN[3] = {0.408f, 0.447f, 0.470f};
static const float STD[3]  = {0.289f, 0.274f, 0.278f};

// ==================== Bitmap -> Float Array ====================

bool BitmapToInputBuffer(JNIEnv *env, jobject bitmap, float *inputData,
                          int inputWidth, int inputHeight) {
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) {
        LOGE("Failed to get bitmap info");
        return false;
    }

    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0) {
        LOGE("Failed to lock bitmap pixels");
        return false;
    }

    int bmpW = info.width, bmpH = info.height;
    uint8_t *src = static_cast<uint8_t *>(pixels);

    // Simple resize + RGB extraction + normalize
    float scaleX = (float)bmpW / inputWidth;
    float scaleY = (float)bmpH / inputHeight;

    for (int y = 0; y < inputHeight; y++) {
        for (int x = 0; x < inputWidth; x++) {
            int srcX = std::min((int)(x * scaleX), bmpW - 1);
            int srcY = std::min((int)(y * scaleY), bmpH - 1);

            int idx = srcY * info.stride + srcX * 4; // RGBA_8888

            uint8_t r = src[idx];
            uint8_t g = src[idx + 1];
            uint8_t b = src[idx + 2];

            int outIdx = y * inputWidth + x;
            inputData[0 * inputHeight * inputWidth + outIdx] = (r / 255.0f - MEAN[0]) / STD[0];
            inputData[1 * inputHeight * inputWidth + outIdx] = (g / 255.0f - MEAN[1]) / STD[1];
            inputData[2 * inputHeight * inputWidth + outIdx] = (b / 255.0f - MEAN[2]) / STD[2];
        }
    }

    AndroidBitmap_unlockPixels(env, bitmap);
    return true;
}

// ==================== CenterFace Post-Processing ====================

std::vector<FaceBox> CenterFacePostProcess(
    float *hm, float *wh, float *off, float *kps,
    int featH, int featW, int inputWidth, int inputHeight,
    float threshold, float nmsThreshold) {

    std::vector<FaceBox> detections;
    float strideX = (float)inputWidth / featW;
    float strideY = (float)inputHeight / featH;

    // Step 1: find local peaks in heatmap with 3x3 max pooling
    for (int y = 1; y < featH - 1; y++) {
        for (int x = 1; x < featW - 1; x++) {
            float score = hm[y * featW + x];
            if (score < threshold) continue;

            // Check if center pixel is local maximum
            if (score >= hm[(y-1)*featW + (x-1)] &&
                score >= hm[(y-1)*featW + x] &&
                score >= hm[(y-1)*featW + (x+1)] &&
                score >= hm[y*featW + (x-1)] &&
                score >= hm[y*featW + (x+1)] &&
                score >= hm[(y+1)*featW + (x-1)] &&
                score >= hm[(y+1)*featW + x] &&
                score >= hm[(y+1)*featW + (x+1)]) {

                // Step 2: decode center point with offset
                float offX = off[0 * featH * featW + y * featW + x];
                float offY = off[1 * featH * featW + y * featW + x];
                float cx = (x + offX) * strideX;
                float cy = (y + offY) * strideY;

                // Step 3: decode width/height
                float w = wh[0 * featH * featW + y * featW + x] * strideX;
                float h = wh[1 * featH * featW + y * featW + x] * strideY;

                FaceBox box;
                box.score = score;
                box.x1 = cx - w / 2.0f;
                box.y1 = cy - h / 2.0f;
                box.x2 = cx + w / 2.0f;
                box.y2 = cy + h / 2.0f;

                // Step 4: decode 5 keypoints
                for (int k = 0; k < 5; k++) {
                    float kpX = kps[(k*2) * featH * featW + y * featW + x];
                    float kpY = kps[(k*2+1) * featH * featW + y * featW + x];
                    box.kps[k*2]   = (x + kpX) * strideX;
                    box.kps[k*2+1] = (y + kpY) * strideY;
                }

                detections.push_back(box);
            }
        }
    }

    // Step 5: sort by confidence descending
    std::sort(detections.begin(), detections.end(),
              [](const FaceBox &a, const FaceBox &b) { return a.score > b.score; });

    // Step 6: keep top-K
    if (detections.size() > 100) detections.resize(100);

    // Step 7: NMS
    return NMS(detections, nmsThreshold);
}

// ==================== NMS ====================

float IoU(const FaceBox &a, const FaceBox &b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    float interW = std::max(0.0f, x2 - x1 + 1.0f);
    float interH = std::max(0.0f, y2 - y1 + 1.0f);
    float interArea = interW * interH;
    float areaA = (a.x2 - a.x1 + 1.0f) * (a.y2 - a.y1 + 1.0f);
    float areaB = (b.x2 - b.x1 + 1.0f) * (b.y2 - b.y1 + 1.0f);
    return interArea / (areaA + areaB - interArea + 1e-6f);
}

std::vector<FaceBox> NMS(const std::vector<FaceBox> &boxes, float iouThreshold) {
    std::vector<FaceBox> result;
    std::vector<bool> suppressed(boxes.size(), false);

    for (size_t i = 0; i < boxes.size(); i++) {
        if (suppressed[i]) continue;
        result.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); j++) {
            if (suppressed[j]) continue;
            if (IoU(boxes[i], boxes[j]) > iouThreshold) {
                suppressed[j] = true;
            }
        }
    }
    return result;
}

// ==================== Format Results ====================

std::string FormatFaceResults(const std::vector<FaceBox> &faces) {
    std::ostringstream oss;
    for (size_t i = 0; i < faces.size(); i++) {
        if (i > 0) oss << ";";
        oss << faces[i].score << "_"
            << faces[i].x1 << "_" << faces[i].y1 << "_"
            << faces[i].x2 << "_" << faces[i].y2;
        for (int k = 0; k < 10; k++) {
            oss << "_" << faces[i].kps[k];
        }
    }
    return oss.str();
}

// ==================== JNI Implementation ====================

jlong JNICALL
Java_com_mindspore_facedetection_help_FaceDetectMobile_loadModel(
    JNIEnv *env, jclass clazz, jobject assetManager, jobject modelBuffer, jint numThread) {

    char *buffer = static_cast<char *>(env->GetDirectBufferAddress(modelBuffer));
    jlong bufferSize = env->GetDirectBufferCapacity(modelBuffer);

    if (buffer == nullptr || bufferSize <= 0) {
        LOGE("Invalid model buffer");
        return 0;
    }

    auto *ctx = new mindspore::lite::Context();
    ctx->device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ =
        mindspore::lite::NO_BIND;
    ctx->thread_num_ = numThread;
    ctx->device_list_[0].device_type_ = mindspore::lite::DT_CPU;

    auto *net = new MSNetWork();
    net->CreateSessionMS(buffer, bufferSize, ctx);
    delete ctx;

    if (net->session() == nullptr) {
        LOGE("Failed to create session");
        delete net;
        return 0;
    }

    LOGI("Model loaded successfully");
    return reinterpret_cast<jlong>(net);
}

jstring JNICALL
Java_com_mindspore_facedetection_help_FaceDetectMobile_runNet(
    JNIEnv *env, jclass clazz, jlong netEnv, jobject bitmap) {

    auto *net = reinterpret_cast<MSNetWork *>(netEnv);
    if (net == nullptr || net->session() == nullptr) {
        LOGE("Invalid network handle");
        return env->NewStringUTF("");
    }

    // Get input tensor information
    auto inputTensor = net->session()->GetInputs().front();
    auto inputShape = inputTensor->shape();
    int batch   = inputShape[0];
    int channel = inputShape[1];
    int inH     = inputShape[2];
    int inW     = inputShape[3];

    LOGI("Input tensor shape: [%d, %d, %d, %d]", batch, channel, inH, inW);

    // Preprocess bitmap
    int dataSize = batch * channel * inH * inW;
    auto *inputData = new float[dataSize]();

    if (!BitmapToInputBuffer(env, bitmap, inputData, inW, inH)) {
        delete[] inputData;
        return env->NewStringUTF("");
    }

    // Copy to input tensor
    auto *tensorData = static_cast<float *>(inputTensor->MutableData());
    memcpy(tensorData, inputData, dataSize * sizeof(float));
    delete[] inputData;

    // Run inference
    auto ret = net->session()->RunGraph();
    if (ret != mindspore::lite::RET_OK) {
        LOGE("RunGraph failed: %d", ret);
        return env->NewStringUTF("");
    }

    // Read output tensors (4 heads: hm, wh, off, kps)
    auto outputs = net->session()->GetOutputs();
    if (outputs.size() < 4) {
        LOGE("Expected 4 output tensors, got %zu", outputs.size());
        return env->NewStringUTF("");
    }

    auto *hmData  = static_cast<float *>(outputs[0]->MutableData());
    auto *whData  = static_cast<float *>(outputs[1]->MutableData());
    auto *offData = static_cast<float *>(outputs[2]->MutableData());
    auto *kpsData = static_cast<float *>(outputs[3]->MutableData());

    auto hmShape  = outputs[0]->shape();
    int featH = hmShape[2];
    int featW = hmShape[3];

    LOGI("Output feature map: %d x %d", featH, featW);

    // CenterFace post-processing
    std::vector<FaceBox> faces = CenterFacePostProcess(
        hmData, whData, offData, kpsData,
        featH, featW, inW, inH,
        0.35f,  // confidence threshold
        0.45f   // NMS IoU threshold
    );

    LOGI("Detected %zu faces", faces.size());

    // Format and return
    std::string result = FormatFaceResults(faces);
    return env->NewStringUTF(result.c_str());
}

void JNICALL
Java_com_mindspore_facedetection_help_FaceDetectMobile_unloadModel(
    JNIEnv *env, jclass clazz, jlong netEnv) {

    auto *net = reinterpret_cast<MSNetWork *>(netEnv);
    if (net != nullptr) {
        net->ReleaseNets();
        delete net;
        LOGI("Model unloaded");
    }
}
