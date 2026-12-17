#include <jni.h>

#include <string>

extern "C" JNIEXPORT jstring JNICALL
Java_com_kixchat_app_NativeBridge_engineVersion(JNIEnv* env, jobject /* instance */) {
    const std::string version = "KIX Engine 0.1.0 | UTF-8 byte tokenizer";
    return env->NewStringUTF(version.c_str());
}
