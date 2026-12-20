package com.kixchat.app

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.nio.ByteBuffer

internal data class VideoExportResult(
    val uri: Uri?,
    val savedPath: String
)

internal object VideoExporter {
    private const val WIDTH = 360
    private const val HEIGHT = 640
    private const val FRAME_RATE = 24
    private const val MIME_TYPE = MediaFormat.MIMETYPE_VIDEO_AVC

    fun export(
        context: Context,
        prompt: String,
        chaos: Int,
        durationSeconds: Int,
        sceneModel: NeuralSceneModel?,
        generationSeed: Long,
        onProgress: (Int) -> Unit
    ): VideoExportResult {
        val outputDirectory = File(
            context.getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: context.filesDir,
            "KixVideo"
        )
        if (!outputDirectory.exists() && !outputDirectory.mkdirs()) {
            throw IllegalStateException("Could not create the video output folder.")
        }
        val file = File(outputDirectory, "kix_weird_" + System.currentTimeMillis() + ".mp4")
        try {
            encodeMp4(file, prompt, chaos, durationSeconds, sceneModel, generationSeed, onProgress)
            return publishVideo(context, file)
        } catch (error: Exception) {
            file.delete()
            throw error
        }
    }

    private fun encodeMp4(
        outputFile: File,
        prompt: String,
        chaos: Int,
        durationSeconds: Int,
        sceneModel: NeuralSceneModel?,
        generationSeed: Long,
        onProgress: (Int) -> Unit
    ) {
        val encoderInfo = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.firstOrNull { info ->
            info.isEncoder && info.supportedTypes.any { it.equals(MIME_TYPE, ignoreCase = true) } &&
                supportedColorFormat(info) != null
        } ?: throw IllegalStateException("This device has no compatible H.264 video encoder.")

        val colorFormat = supportedColorFormat(encoderInfo)
            ?: throw IllegalStateException("No supported YUV420 input format was found.")
        val format = MediaFormat.createVideoFormat(MIME_TYPE, WIDTH, HEIGHT).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat)
            setInteger(MediaFormat.KEY_BIT_RATE, 1_500_000)
            setInteger(MediaFormat.KEY_FRAME_RATE, FRAME_RATE)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }

        val codec = MediaCodec.createByCodecName(encoderInfo.name)
        val muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var muxerStarted = false
        var codecStarted = false
        var trackIndex = -1
        var sawEndOfStream = false
        val bufferInfo = MediaCodec.BufferInfo()

        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            codecStarted = true

            fun drainEncoder(endOfStream: Boolean) {
                var idlePolls = 0
                while (true) {
                    val outputIndex = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                    when {
                        outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream || idlePolls++ > 40) return
                        }
                        outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (muxerStarted) {
                                throw IllegalStateException("Encoder changed its output format more than once.")
                            }
                            trackIndex = muxer.addTrack(codec.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                        outputIndex == MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED -> Unit
                        outputIndex >= 0 -> {
                            val encodedData = codec.getOutputBuffer(outputIndex)
                            if (bufferInfo.size > 0) {
                                if (!muxerStarted || encodedData == null) {
                                    throw IllegalStateException("Video encoder produced data before its format was ready.")
                                }
                                encodedData.position(bufferInfo.offset)
                                encodedData.limit(bufferInfo.offset + bufferInfo.size)
                                muxer.writeSampleData(trackIndex, encodedData, bufferInfo)
                            }
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                sawEndOfStream = true
                            }
                            codec.releaseOutputBuffer(outputIndex, false)
                            if (sawEndOfStream) return
                        }
                    }
                }
            }

            val totalFrames = durationSeconds * FRAME_RATE
            for (frameIndex in 0 until totalFrames) {
                var inputIndex = codec.dequeueInputBuffer(10_000L)
                var waitCount = 0
                while (inputIndex < 0 && waitCount++ < 100) {
                    drainEncoder(false)
                    inputIndex = codec.dequeueInputBuffer(10_000L)
                }
                if (inputIndex < 0) {
                    throw IllegalStateException("The video encoder stopped accepting frames.")
                }

                val bitmap = Bitmap.createBitmap(WIDTH, HEIGHT, Bitmap.Config.ARGB_8888)
                try {
                    val frameCanvas = Canvas(bitmap)
                    WeirdVideoRenderer.render(
                        frameCanvas,
                        WIDTH.toFloat(),
                        HEIGHT.toFloat(),
                        prompt,
                        chaos,
                        frameIndex.toFloat() / FRAME_RATE,
                        sceneModel,
                        generationSeed
                    )
                    val image = if (colorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible) {
                        codec.getInputImage(inputIndex)
                    } else null

                    if (image != null) {
                        writeToImage(image, bitmap)
                        image.close()
                        codec.queueInputBuffer(
                            inputIndex, 0, WIDTH * HEIGHT * 3 / 2,
                            frameIndex * 1_000_000L / FRAME_RATE, 0
                        )
                    } else {
                        val input = codec.getInputBuffer(inputIndex)
                            ?: throw IllegalStateException("The video encoder returned an empty input buffer.")
                        input.clear()
                        val yuv = bitmapToYuv420(bitmap, colorFormat)
                        if (input.remaining() < yuv.size) {
                            throw IllegalStateException("The video encoder input buffer is too small.")
                        }
                        input.put(yuv)
                        codec.queueInputBuffer(
                            inputIndex, 0, yuv.size,
                            frameIndex * 1_000_000L / FRAME_RATE, 0
                        )
                    }
                } finally {
                    bitmap.recycle()
                }
                drainEncoder(false)
                onProgress(((frameIndex + 1) * 100) / totalFrames)
            }

            var endInputIndex = codec.dequeueInputBuffer(10_000L)
            var endWaitCount = 0
            while (endInputIndex < 0 && endWaitCount++ < 100) {
                drainEncoder(false)
                endInputIndex = codec.dequeueInputBuffer(10_000L)
            }
            if (endInputIndex < 0) {
                throw IllegalStateException("Could not finish the video stream.")
            }
            codec.queueInputBuffer(
                endInputIndex, 0, 0,
                totalFrames * 1_000_000L / FRAME_RATE,
                MediaCodec.BUFFER_FLAG_END_OF_STREAM
            )
            drainEncoder(true)
            if (!sawEndOfStream || !muxerStarted) {
                throw IllegalStateException("The MP4 encoder did not finish correctly.")
            }
        } finally {
            if (codecStarted) {
                try { codec.stop() } catch (_: Exception) { }
            }
            codec.release()
            if (muxerStarted) {
                try { muxer.stop() } catch (_: Exception) { }
            }
            muxer.release()
        }
    }

    private fun supportedColorFormat(info: MediaCodecInfo): Int? {
        val formats = info.getCapabilitiesForType(MIME_TYPE).colorFormats
        return when {
            formats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar) ->
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar
            formats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar) ->
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
            formats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible) ->
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            else -> null
        }
    }

    private fun bitmapToYuv420(bitmap: Bitmap, colorFormat: Int): ByteArray {
        val pixels = IntArray(WIDTH * HEIGHT)
        bitmap.getPixels(pixels, 0, WIDTH, 0, 0, WIDTH, HEIGHT)
        val ySize = WIDTH * HEIGHT
        val chromaSize = ySize / 4
        val output = ByteArray(ySize + chromaSize * 2)

        for (row in 0 until HEIGHT) {
            for (column in 0 until WIDTH) {
                val color = pixels[row * WIDTH + column]
                val red = (color shr 16) and 0xff
                val green = (color shr 8) and 0xff
                val blue = color and 0xff
                output[row * WIDTH + column] = yValue(red, green, blue).toByte()
            }
        }

        for (row in 0 until HEIGHT step 2) {
            for (column in 0 until WIDTH step 2) {
                var red = 0
                var green = 0
                var blue = 0
                repeat(4) { sample ->
                    val sampleRow = row + sample / 2
                    val sampleColumn = column + sample % 2
                    val color = pixels[sampleRow * WIDTH + sampleColumn]
                    red += (color shr 16) and 0xff
                    green += (color shr 8) and 0xff
                    blue += color and 0xff
                }
                red /= 4
                green /= 4
                blue /= 4
                val chromaIndex = (row / 2) * (WIDTH / 2) + column / 2
                val u = uValue(red, green, blue).toByte()
                val v = vValue(red, green, blue).toByte()
                if (colorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar) {
                    val index = ySize + chromaIndex * 2
                    output[index] = u
                    output[index + 1] = v
                } else {
                    output[ySize + chromaIndex] = u
                    output[ySize + chromaSize + chromaIndex] = v
                }
            }
        }
        return output
    }

    private fun writeToImage(image: android.media.Image, bitmap: Bitmap) {
        val pixels = IntArray(WIDTH * HEIGHT)
        bitmap.getPixels(pixels, 0, WIDTH, 0, 0, WIDTH, HEIGHT)
        val planes = image.planes
        if (planes.size < 3) {
            throw IllegalStateException("The encoder exposed an invalid YUV input image.")
        }
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer

        for (row in 0 until HEIGHT) {
            for (column in 0 until WIDTH) {
                val color = pixels[row * WIDTH + column]
                val index = row * yPlane.rowStride + column * yPlane.pixelStride
                yBuffer.put(index, yValue((color shr 16) and 0xff, (color shr 8) and 0xff, color and 0xff).toByte())
            }
        }
        for (row in 0 until HEIGHT step 2) {
            for (column in 0 until WIDTH step 2) {
                var red = 0
                var green = 0
                var blue = 0
                repeat(4) { sample ->
                    val color = pixels[(row + sample / 2) * WIDTH + column + sample % 2]
                    red += (color shr 16) and 0xff
                    green += (color shr 8) and 0xff
                    blue += color and 0xff
                }
                red /= 4
                green /= 4
                blue /= 4
                val chromaRow = row / 2
                val chromaColumn = column / 2
                uBuffer.put(
                    chromaRow * uPlane.rowStride + chromaColumn * uPlane.pixelStride,
                    uValue(red, green, blue).toByte()
                )
                vBuffer.put(
                    chromaRow * vPlane.rowStride + chromaColumn * vPlane.pixelStride,
                    vValue(red, green, blue).toByte()
                )
            }
        }
    }

    private fun yValue(r: Int, g: Int, b: Int): Int =
        (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(0, 255)

    private fun uValue(r: Int, g: Int, b: Int): Int =
        (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255)

    private fun vValue(r: Int, g: Int, b: Int): Int =
        (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255)

    private fun publishVideo(context: Context, file: File): VideoExportResult {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            return VideoExportResult(null, file.absolutePath)
        }

        val name = file.name
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            put(
                MediaStore.MediaColumns.RELATIVE_PATH,
                Environment.DIRECTORY_MOVIES + "/KixVideo"
            )
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("Could not create a video in the gallery.")
        try {
            resolver.openOutputStream(uri, "w")?.use { output ->
                file.inputStream().use { input -> input.copyTo(output) }
            } ?: throw IllegalStateException("Could not write the generated video.")
            val readyValues = ContentValues().apply {
                put(MediaStore.MediaColumns.IS_PENDING, 0)
            }
            resolver.update(uri, readyValues, null, null)
            file.delete()
            return VideoExportResult(uri, "Movies/KixVideo/" + name)
        } catch (error: Exception) {
            resolver.delete(uri, null, null)
            throw error
        }
    }
}
