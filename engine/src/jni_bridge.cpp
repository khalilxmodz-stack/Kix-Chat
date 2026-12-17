#include <jni.h>

#include "kix/inference.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace {
kix::InferenceEngine g_engine;
std::mutex g_engine_mutex;
std::string g_last_error;

void append_utf8(std::string& output, std::uint32_t codepoint) {
    if (codepoint <= 0x7FU) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FFU) {
        output.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0xFFFFU) {
        output.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        output.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    }
}

std::string from_java_string(JNIEnv* env, jstring value) {
    if (value == nullptr) return {};
    const jsize length = env->GetStringLength(value);
    const jchar* chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) return {};

    std::string output;
    output.reserve(static_cast<std::size_t>(length) * 3U);
    for (jsize i = 0; i < length; ++i) {
        std::uint32_t codepoint = chars[i];
        if (codepoint >= 0xD800U && codepoint <= 0xDBFFU &&
            i + 1 < length && chars[i + 1] >= 0xDC00U && chars[i + 1] <= 0xDFFFU) {
            codepoint = 0x10000U + ((codepoint - 0xD800U) << 10U) +
                        (static_cast<std::uint32_t>(chars[++i]) - 0xDC00U);
        } else if (codepoint >= 0xD800U && codepoint <= 0xDFFFU) {
            codepoint = 0xFFFDU;
        }
        append_utf8(output, codepoint);
    }
    env->ReleaseStringChars(value, chars);
    return output;
}

jstring to_java_string(JNIEnv* env, const std::string& input) {
    std::vector<jchar> output;
    output.reserve(input.size());
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    std::size_t i = 0;
    while (i < input.size()) {
        std::uint32_t codepoint = 0xFFFDU;
        std::size_t count = 1;
        const unsigned char first = bytes[i];
        if (first < 0x80U) {
            codepoint = first;
        } else if ((first & 0xE0U) == 0xC0U && i + 1 < input.size() &&
                   (bytes[i + 1] & 0xC0U) == 0x80U) {
            codepoint = ((first & 0x1FU) << 6U) | (bytes[i + 1] & 0x3FU);
            count = 2;
            if (codepoint < 0x80U) codepoint = 0xFFFDU;
        } else if ((first & 0xF0U) == 0xE0U && i + 2 < input.size() &&
                   (bytes[i + 1] & 0xC0U) == 0x80U &&
                   (bytes[i + 2] & 0xC0U) == 0x80U) {
            codepoint = ((first & 0x0FU) << 12U) |
                        ((bytes[i + 1] & 0x3FU) << 6U) | (bytes[i + 2] & 0x3FU);
            count = 3;
            if (codepoint < 0x800U || (codepoint >= 0xD800U && codepoint <= 0xDFFFU)) {
                codepoint = 0xFFFDU;
            }
        } else if ((first & 0xF8U) == 0xF0U && i + 3 < input.size() &&
                   (bytes[i + 1] & 0xC0U) == 0x80U &&
                   (bytes[i + 2] & 0xC0U) == 0x80U &&
                   (bytes[i + 3] & 0xC0U) == 0x80U) {
            codepoint = ((first & 0x07U) << 18U) |
                        ((bytes[i + 1] & 0x3FU) << 12U) |
                        ((bytes[i + 2] & 0x3FU) << 6U) | (bytes[i + 3] & 0x3FU);
            count = 4;
            if (codepoint < 0x10000U || codepoint > 0x10FFFFU) codepoint = 0xFFFDU;
        }
        i += count;
        if (codepoint <= 0xFFFFU) {
            output.push_back(static_cast<jchar>(codepoint));
        } else {
            codepoint -= 0x10000U;
            output.push_back(static_cast<jchar>(0xD800U + (codepoint >> 10U)));
            output.push_back(static_cast<jchar>(0xDC00U + (codepoint & 0x3FFU)));
        }
    }
    return env->NewString(output.data(), static_cast<jsize>(output.size()));
}
}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_kixchat_app_NativeBridge_engineVersion(JNIEnv* env, jobject /* instance */) {
    return to_java_string(env, "KIX Engine 0.2.0 | C++ Transformer CPU runtime");
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_kixchat_app_NativeBridge_loadModel(
    JNIEnv* env, jobject /* instance */, jstring model_path) {
    const std::string path = from_java_string(env, model_path);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    if (!g_engine.load_model(path, &g_last_error)) {
        return JNI_FALSE;
    }
    g_last_error.clear();
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_kixchat_app_NativeBridge_lastError(JNIEnv* env, jobject /* instance */) {
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    return to_java_string(env, g_last_error);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_kixchat_app_NativeBridge_generate(
    JNIEnv* env, jobject /* instance */, jstring prompt, jint max_new_tokens) {
    const std::string input = from_java_string(env, prompt);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    try {
        if (max_new_tokens < 0) {
            g_last_error = "Generation length cannot be negative";
            return to_java_string(env, {});
        }
        const auto result = g_engine.generate(input, static_cast<std::uint32_t>(max_new_tokens));
        g_last_error.clear();
        return to_java_string(env, result);
    } catch (const std::exception& exception) {
        g_last_error = exception.what();
        return to_java_string(env, {});
    }
}
