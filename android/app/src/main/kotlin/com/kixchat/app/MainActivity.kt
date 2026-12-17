package com.kixchat.app

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var messageList: LinearLayout
    private lateinit var messageScroll: ScrollView
    private lateinit var modelStatus: TextView
    private lateinit var importButton: Button
    private lateinit var sendButton: Button

    private val worker = Executors.newSingleThreadExecutor()
    private var engineAvailable = false
    private var modelLoaded = false

    companion object {
        private const val REQUEST_MODEL = 4102
        private const val MAX_MODEL_FILE_BYTES = 1024L * 1024L * 1024L
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(11, 16, 32)
        window.navigationBarColor = Color.rgb(11, 16, 32)

        val engineVersion = try {
            NativeBridge.engineVersion().also { engineAvailable = true }
        } catch (_: UnsatisfiedLinkError) {
            "المحرك الأصلي غير متاح"
        } catch (_: Exception) {
            "تعذر تحميل المحرك"
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.START
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            setPadding(dp(18), dp(20), dp(18), dp(12))
            setBackgroundColor(Color.rgb(11, 16, 32))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 0, 0, dp(12))
        }

        val title = TextView(this).apply {
            text = "Kix Chat"
            textSize = 27f
            setTextColor(Color.WHITE)
            typeface = Typeface.create("sans-serif", Typeface.BOLD)
        }
        val subtitle = TextView(this).apply {
            text = "ذكاء اصطناعي محلي • دون إنترنت"
            textSize = 13f
            setTextColor(Color.rgb(139, 157, 184))
            setPadding(0, dp(4), 0, 0)
        }
        modelStatus = TextView(this).apply {
            text = if (engineAvailable) {
                "$engineVersion\nلم يتم تحميل نموذج بعد"
            } else {
                engineVersion
            }
            textSize = 11f
            setTextColor(Color.rgb(96, 214, 177))
            setPadding(0, dp(7), 0, dp(4))
        }
        importButton = Button(this).apply {
            text = "استيراد نموذج KIX (.kix)"
            textSize = 13f
            isAllCaps = false
            isEnabled = engineAvailable
            setOnClickListener { openModelPicker() }
        }
        header.addView(title)
        header.addView(subtitle)
        header.addView(modelStatus)
        header.addView(importButton)
        root.addView(header)

        messageList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), 0, dp(8))
        }
        messageScroll = ScrollView(this).apply {
            isFillViewport = true
            addView(
                messageList,
                android.widget.FrameLayout.LayoutParams(
                    android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                    android.view.ViewGroup.LayoutParams.WRAP_CONTENT
                )
            )
        }
        root.addView(
            messageScroll,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        )

        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(12), 0, 0)
        }

        val input = EditText(this).apply {
            hint = "اكتب رسالتك..."
            textSize = 15f
            minHeight = dp(52)
            maxLines = 3
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            setTextColor(Color.WHITE)
            setHintTextColor(Color.rgb(135, 149, 173))
            setPadding(dp(14), dp(10), dp(14), dp(10))
            textDirection = View.TEXT_DIRECTION_FIRST_STRONG
            background = roundedBackground(Color.rgb(24, 34, 53), dp(16).toFloat())
        }

        sendButton = Button(this).apply {
            text = "إرسال"
            textSize = 14f
            isAllCaps = false
            setTextColor(Color.rgb(9, 24, 29))
            backgroundTintList = android.content.res.ColorStateList.valueOf(
                Color.rgb(96, 214, 177)
            )
        }

        inputRow.addView(
            input,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        )
        inputRow.addView(
            sendButton,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(52)
            ).apply {
                marginStart = dp(8)
            }
        )
        root.addView(inputRow)

        sendButton.setOnClickListener {
            val prompt = input.text.toString().trim()
            if (prompt.isNotEmpty()) {
                addMessage("أنت", prompt, fromUser = true)
                input.text.clear()
                generateReply(prompt)
            }
        }

        addMessage(
            "Kix Chat",
            "مرحباً! استورد ملف KIXM الذي تم تصديره من أداة التدريب لتفعيل التوليد المحلي.\n" +
                "هذه نسخة تجريبية من محرك CPU؛ جودة الإجابة تعتمد على بيانات النموذج وتدريبه.",
            fromUser = false
        )
        setContentView(root)
    }

    private fun openModelPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/octet-stream"
        }
        startActivityForResult(intent, REQUEST_MODEL)
    }

    @Deprecated("Uses the platform document picker for broad Android compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_MODEL || resultCode != Activity.RESULT_OK) return
        val uri = data?.data ?: return
        importModel(uri)
    }

    private fun importModel(uri: Uri) {
        importButton.isEnabled = false
        modelStatus.text = "يتم نسخ وفحص النموذج..."
        worker.execute {
            var importedFile: File? = null
            var failure: String? = null
            try {
                val destination = File(filesDir, "kix_model.kix")
                val temporary = File(filesDir, "kix_model.kix.tmp")
                contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(temporary).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        var total = 0L
                        while (true) {
                            val count = input.read(buffer)
                            if (count < 0) break
                            total += count
                            if (total > MAX_MODEL_FILE_BYTES) {
                                throw IOException("ملف النموذج أكبر من الحد المسموح (1 GB)")
                            }
                            output.write(buffer, 0, count)
                        }
                        output.fd.sync()
                    }
                } ?: throw IOException("تعذر فتح الملف المحدد")

                if (!temporary.renameTo(destination)) {
                    temporary.copyTo(destination, overwrite = true)
                    temporary.delete()
                }
                val loaded = NativeBridge.loadModel(destination.absolutePath)
                if (!loaded) {
                    failure = NativeBridge.lastError().ifBlank { "صيغة النموذج غير مدعومة" }
                    destination.delete()
                } else {
                    importedFile = destination
                }
            } catch (error: Exception) {
                failure = error.message ?: "فشل استيراد النموذج"
            }

            runOnUiThread {
                importButton.isEnabled = engineAvailable
                modelLoaded = importedFile != null
                if (modelLoaded) {
                    modelStatus.text = "النموذج محمّل محلياً: ${importedFile?.length()} bytes"
                    addMessage("Kix Chat", "تم تحميل نموذج KIX بنجاح. التوليد يعمل محلياً على الجهاز.", false)
                } else {
                    modelStatus.text = "لم يتم تحميل نموذج"
                    addMessage("Kix Chat", "فشل تحميل النموذج: $failure", false)
                }
            }
        }
    }

    private fun generateReply(prompt: String) {
        if (!engineAvailable || !modelLoaded) {
            addMessage(
                "Kix Chat",
                "استورد ملف نموذج KIX أولاً باستخدام الزر الموجود أعلى الشاشة.",
                fromUser = false
            )
            return
        }

        sendButton.isEnabled = false
        modelStatus.text = "KIX يولّد النص محلياً..."
        worker.execute {
            try {
                val response = NativeBridge.generate(prompt, 64)
                val error = NativeBridge.lastError()
                runOnUiThread {
                    sendButton.isEnabled = true
                    modelStatus.text = "النموذج يعمل محلياً"
                    if (response.isNotEmpty()) {
                        addMessage("Kix Chat", response, fromUser = false)
                    } else {
                        addMessage(
                            "Kix Chat",
                            error.ifBlank { "لم ينتج النموذج نصاً في هذه المحاولة." },
                            fromUser = false
                        )
                    }
                }
            } catch (exception: Exception) {
                runOnUiThread {
                    sendButton.isEnabled = true
                    modelStatus.text = "المحرك جاهز"
                    addMessage("Kix Chat", "حدث خطأ في التوليد: ${exception.message}", false)
                }
            }
        }
    }

    private fun addMessage(sender: String, body: String, fromUser: Boolean) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (fromUser) Gravity.END else Gravity.START
            setPadding(0, dp(6), 0, dp(6))
        }

        val senderView = TextView(this).apply {
            text = sender
            textSize = 12f
            setTextColor(Color.rgb(139, 157, 184))
            setPadding(dp(3), 0, dp(3), dp(5))
        }

        val bubble = TextView(this).apply {
            text = body
            textSize = 15f
            setTextColor(Color.rgb(235, 241, 250))
            textDirection = View.TEXT_DIRECTION_FIRST_STRONG
            setPadding(dp(14), dp(11), dp(14), dp(11))
            background = roundedBackground(
                if (fromUser) Color.rgb(34, 75, 82) else Color.rgb(24, 34, 53),
                dp(16).toFloat()
            )
            maxWidth = resources.displayMetrics.widthPixels - dp(88)
        }

        row.addView(senderView)
        row.addView(bubble)
        messageList.addView(row)
        messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun roundedBackground(color: Int, radius: Float): GradientDrawable =
        GradientDrawable().apply {
            setColor(color)
            cornerRadius = radius
        }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        worker.shutdownNow()
        super.onDestroy()
    }
}
