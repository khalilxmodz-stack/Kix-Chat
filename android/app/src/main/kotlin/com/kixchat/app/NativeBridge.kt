package com.kixchat.app

/**
 * JNI boundary for the local Kix engine.
 *
 * The library is optional during early UI development. Callers must handle
 * UnsatisfiedLinkError so a missing native library never crashes the UI.
 */
object NativeBridge {
    init {
        System.loadLibrary("kix_engine")
    }

    external fun engineVersion(): String
}
