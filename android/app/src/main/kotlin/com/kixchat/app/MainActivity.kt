package com.kixchat.app

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

class MainActivity : Activity() {
    private lateinit var messageList: LinearLayout
    private lateinit var messageScroll: ScrollView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(11, 16, 32)
        window.navigationBarColor = Color.rgb(11, 16, 32)

        val engineStatus = try {
            NativeBridge.engineVersion()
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
            setPadding(0, 0, 0, dp(16))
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
        val engineLabel = TextView(this).apply {
            text = engineStatus
            textSize = 11f
            setTextColor(Color.rgb(96, 214, 177))
            setPadding(0, dp(7), 0, 0)
        }
        header.addView(title)
        header.addView(subtitle)
        header.addView(engineLabel)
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

        val send = Button(this).apply {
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
            send,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(52)
            ).apply {
                marginStart = dp(8)
            }
        )
        root.addView(inputRow)

        send.setOnClickListener {
            val prompt = input.text.toString().trim()
            if (prompt.isNotEmpty()) {
                addMessage("أنت", prompt, fromUser = true)
                input.text.clear()
                addMessage(
                    "Kix Chat",
                    "تم استلام رسالتك. نموذج اللغة لم يُدرّب أو يُثبّت داخل التطبيق بعد؛ هذه النسخة تختبر الواجهة ومحرك C++ فقط.",
                    fromUser = false
                )
            }
        }

        addMessage(
            "Kix Chat",
            "مرحباً! هذه النسخة التأسيسية من Kix Chat. نعمل حالياً على بناء النموذج اللغوي من الصفر. لن يتم إرسال رسائلك إلى خادم خارجي.",
            fromUser = false
        )

        setContentView(root)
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
}
