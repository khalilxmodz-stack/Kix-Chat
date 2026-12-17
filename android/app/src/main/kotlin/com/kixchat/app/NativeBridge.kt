package com.kixchat.app

/** JNI boundary for the local Kix CPU inference engine. */
object NativeBridge {
    init {
        System.loadLibrary("kix_engine")
    }

    external fun engineVersion(): String
    external fun loadModel(path: String): Boolean
    external fun lastError(): String
    external fun generate(prompt: String, maxNewTokens: Int): String
}
