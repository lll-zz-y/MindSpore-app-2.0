/**
 * DeepLabV3 Semantic Segmentation JNI implementation
 */

#include "FaceDetectNetNative.h"
#include "MSNetWork.h"
#include <android/log.h>
#include <android/bitmap.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <context.h>
#include <lite_session.h>
#include <model.h>
#include <errorcode.h>

#define TAG "DeepLabV3JNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static const float MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float STD[3]  = {0.229f, 0.224f, 0.225f};

namespace {

enum class Layout {
    NCHW,
    NHWC
};

struct TensorImageSpec {
    Layout layout;
    int width;
    int height;
    int channels;
};

std::string ShapeToString(const std::vector<int> &shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i > 0) text += ", ";
        text += std::to_string(shape[i]);
    }
    text += "]";
    return text;
}

bool ResolveInputSpec(const std::vector<int> &shape, TensorImageSpec *spec) {
    if (shape.size() != 4 || shape[0] != 1) {
        return false;
    }
    if (shape[1] == 3) {
        spec->layout = Layout::NCHW;
        spec->channels = shape[1];
        spec->height = shape[2];
        spec->width = shape[3];
        return true;
    }
    if (shape[3] == 3) {
        spec->layout = Layout::NHWC;
        spec->channels = shape[3];
        spec->height = shape[1];
        spec->width = shape[2];
        return true;
    }
    return false;
}

bool ResolveOutputSpec(const std::vector<int> &shape, TensorImageSpec *spec) {
    if (shape.size() == 4 && shape[0] == 1) {
        bool nchw = shape[1] > 1 && shape[1] <= 256 && shape[2] > 8 && shape[3] > 8;
        bool nhwc = shape[3] > 1 && shape[3] <= 256 && shape[1] > 8 && shape[2] > 8;
        if (nchw && (!nhwc || shape[1] <= shape[3])) {
            spec->layout = Layout::NCHW;
            spec->channels = shape[1];
            spec->height = shape[2];
            spec->width = shape[3];
            return true;
        }
        if (nhwc) {
            spec->layout = Layout::NHWC;
            spec->channels = shape[3];
            spec->height = shape[1];
            spec->width = shape[2];
            return true;
        }
    }
    return false;
}

int InputOffset(const TensorImageSpec &spec, int c, int y, int x) {
    if (spec.layout == Layout::NCHW) {
        return c * spec.height * spec.width + y * spec.width + x;
    }
    return (y * spec.width + x) * spec.channels + c;
}

int OutputOffset(const TensorImageSpec &spec, int c, int y, int x) {
    if (spec.layout == Layout::NCHW) {
        return c * spec.height * spec.width + y * spec.width + x;
    }
    return (y * spec.width + x) * spec.channels + c;
}

bool BitmapToInputBuffer(JNIEnv *env, jobject bitmap, float *inputData, const TensorImageSpec &spec) {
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
    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        LOGE("Unsupported bitmap format: %d", info.format);
        AndroidBitmap_unlockPixels(env, bitmap);
        return false;
    }

    int bmpW = info.width, bmpH = info.height;
    uint8_t *src = static_cast<uint8_t *>(pixels);
    float scaleX = (float)bmpW / spec.width;
    float scaleY = (float)bmpH / spec.height;
    for (int y = 0; y < spec.height; y++) {
        for (int x = 0; x < spec.width; x++) {
            int sx = std::min((int)(x * scaleX), bmpW - 1);
            int sy = std::min((int)(y * scaleY), bmpH - 1);
            int idx = sy * info.stride + sx * 4;
            float r = src[idx] / 255.0f;
            float g = src[idx + 1] / 255.0f;
            float b = src[idx + 2] / 255.0f;
            inputData[InputOffset(spec, 0, y, x)] = (r - MEAN[0]) / STD[0];
            inputData[InputOffset(spec, 1, y, x)] = (g - MEAN[1]) / STD[1];
            inputData[InputOffset(spec, 2, y, x)] = (b - MEAN[2]) / STD[2];
        }
    }
    AndroidBitmap_unlockPixels(env, bitmap);
    return true;
}

SegResult PostProcess(float *output, const TensorImageSpec &spec) {
    SegResult res;
    res.outW = spec.width;
    res.outH = spec.height;
    res.classIndices.resize(spec.width * spec.height);
    res.classPercentages.resize(spec.channels, 0.0f);
    int totalPixels = spec.width * spec.height;
    std::vector<int> classCount(spec.channels, 0);
    for (int y = 0; y < spec.height; y++) {
        for (int x = 0; x < spec.width; x++) {
            float maxVal = -1e9f;
            int maxClass = 0;
            for (int c = 0; c < spec.channels; c++) {
                float val = output[OutputOffset(spec, c, y, x)];
                if (val > maxVal) { maxVal = val; maxClass = c; }
            }
            res.classIndices[y * spec.width + x] = (uint8_t)maxClass;
            classCount[maxClass]++;
        }
    }
    for (int c = 0; c < spec.channels; c++) {
        res.classPercentages[c] = (float)classCount[c] / totalPixels * 100.0f;
    }
    return res;
}

}  // namespace

// ==================== JNI Implementation ====================

jlong JNICALL
Java_com_mindspore_semanticseg_help_Segmentor_loadModel(
    JNIEnv *env, jclass clazz, jobject assetManager, jobject modelBuffer, jint numThread) {

    char *buffer = static_cast<char *>(env->GetDirectBufferAddress(modelBuffer));
    jlong bufferSize = env->GetDirectBufferCapacity(modelBuffer);
    if (buffer == nullptr || bufferSize <= 0) { LOGE("Invalid model buffer"); return 0; }

    auto *ctx = new mindspore::lite::Context();
    ctx->device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
    ctx->thread_num_ = numThread;
    ctx->device_list_[0].device_type_ = mindspore::lite::DT_CPU;

    auto *net = new MSNetWork();
    net->CreateSessionMS(buffer, bufferSize, ctx);
    delete ctx;
    if (net->session() == nullptr) { LOGE("Failed to create session"); delete net; return 0; }
    LOGI("DeepLabV3 model loaded successfully");
    return reinterpret_cast<jlong>(net);
}

jbyteArray JNICALL
Java_com_mindspore_semanticseg_help_Segmentor_runNet(
    JNIEnv *env, jclass clazz, jlong netEnv, jobject bitmap, jintArray outDims) {

    auto *net = reinterpret_cast<MSNetWork *>(netEnv);
    if (net == nullptr || net->session() == nullptr) { LOGE("Invalid network handle"); return nullptr; }

    auto inputs = net->session()->GetInputs();
    if (inputs.empty()) { LOGE("No input tensors"); return nullptr; }
    auto inputTensor = inputs.front();
    if (inputTensor->data_type() != mindspore::kNumberTypeFloat32) {
        LOGE("Unsupported input data type: %d", inputTensor->data_type());
        return nullptr;
    }
    auto inShape = inputTensor->shape();
    TensorImageSpec inputSpec;
    if (!ResolveInputSpec(inShape, &inputSpec)) {
        LOGE("Unsupported input shape: %s", ShapeToString(inShape).c_str());
        return nullptr;
    }
    LOGI("Input shape: %s layout=%s", ShapeToString(inShape).c_str(),
         inputSpec.layout == Layout::NCHW ? "NCHW" : "NHWC");

    int dataSize = inputTensor->ElementsNum();
    auto *inputData = new float[dataSize]();
    if (!BitmapToInputBuffer(env, bitmap, inputData, inputSpec)) { delete[] inputData; return nullptr; }
    memcpy(static_cast<float *>(inputTensor->MutableData()), inputData, dataSize * sizeof(float));
    delete[] inputData;

    if (net->session()->RunGraph() != mindspore::lite::RET_OK) { LOGE("RunGraph failed"); return nullptr; }

    auto outputs = net->session()->GetOutputs();
    if (outputs.empty()) { LOGE("No output tensors"); return nullptr; }
    mindspore::tensor::MSTensor *outTensor = nullptr;
    for (auto &kv : outputs) { outTensor = kv.second; break; }
    if (outTensor == nullptr || outTensor->data_type() != mindspore::kNumberTypeFloat32) {
        LOGE("Unsupported output data type");
        return nullptr;
    }

    auto outShape = outTensor->shape();
    TensorImageSpec outputSpec;
    if (!ResolveOutputSpec(outShape, &outputSpec)) {
        LOGE("Unsupported output shape: %s", ShapeToString(outShape).c_str());
        return nullptr;
    }
    int numClasses = outputSpec.channels;
    LOGI("Output shape: %s layout=%s", ShapeToString(outShape).c_str(),
         outputSpec.layout == Layout::NCHW ? "NCHW" : "NHWC");

    auto *outData = static_cast<float *>(outTensor->MutableData());
    auto segResult = PostProcess(outData, outputSpec);
    for (int c = 0; c < numClasses && c < static_cast<int>(segResult.classPercentages.size()); c++) {
        if (segResult.classPercentages[c] > 1.0f) {
            LOGI("Class %d: %.2f%%", c, segResult.classPercentages[c]);
        }
    }

    jint dims[2] = {segResult.outW, segResult.outH};
    env->SetIntArrayRegion(outDims, 0, 2, dims);

    jbyteArray result = env->NewByteArray(segResult.classIndices.size());
    env->SetByteArrayRegion(result, 0, segResult.classIndices.size(),
                            reinterpret_cast<const jbyte *>(segResult.classIndices.data()));
    return result;
}

void JNICALL
Java_com_mindspore_semanticseg_help_Segmentor_unloadModel(
    JNIEnv *env, jclass clazz, jlong netEnv) {
    auto *net = reinterpret_cast<MSNetWork *>(netEnv);
    if (net != nullptr) { net->ReleaseNets(); delete net; LOGI("Model unloaded"); }
}
