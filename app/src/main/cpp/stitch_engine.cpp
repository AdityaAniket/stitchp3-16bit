#include <jni.h>
#include <android/log.h>
#include <string>

#define LOG_TAG "StitchP3Native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

extern "C"
JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativePipelineStatus(
        JNIEnv* env,
        jobject /* thiz */) {
    LOGI("StitchP3 native core initialized");
    std::string status = "16-bit Display P3 Lossless PNG Engine | Max 1000 MP | Quality-First";
    return env->NewStringUTF(status.c_str());
}
