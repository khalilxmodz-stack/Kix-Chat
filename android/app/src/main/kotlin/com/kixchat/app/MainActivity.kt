package com.kixchat.app

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var promptInput: EditText
    private lateinit var chaosSeek: SeekBar
    private lateinit var durationSeek: SeekBar
    private lateinit var chaosLabel: TextView
    private lateinit var durationLabel: TextView
    private lateinit var statusLabel: TextView
    private lateinit var createButton: Button
    private lateinit var openButton: Button
    private lateinit var preview: WeirdPreviewView
    private var lastVideoUri: Uri? = null
    private var lastVideoPath: String? = null
    private var sceneModel: NeuralSceneModel? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(12, 14, 27)
        window.navigationBarColor = Color.rgb(12, 14, 27)
        sceneModel = NeuralSceneModel.loadOrNull(assets)

        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            setPadding(dp(18), dp(16), dp(18), dp(24))
            setBackgroundColor(Color.rgb(12, 14, 27))
        }

        val title = TextView(this).apply {
            text = "KIX VIDEO"
            textSize = 27f
            setTextColor(Color.WHITE)
            typeface = Typeface.create("sans-serif-black", Typeface.BOLD)
        }
        val subtitle = TextView(this).apply {
            text = "Turn strange ideas into stranger videos."
            textSize = 14f
            setTextColor(Color.rgb(156, 166, 194))
            setPadding(0, dp(3), 0, dp(14))
        }
        page.addView(title)
        page.addView(subtitle)

        preview = WeirdPreviewView(this, sceneModel).apply {
            prompt = "A chicken driving a car on the moon"
            chaos = 85
            background = roundedBackground(Color.rgb(29, 27, 52), dp(18).toFloat())
        }
        page.addView(
            preview,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(286)
            ).apply { bottomMargin = dp(14) }
        )

        addLabel(page, "VIDEO IDEA")
        promptInput = EditText(this).apply {
            hint = "Example: A chicken drives a car on the moon..."
            textSize = 15f
            minLines = 3
            maxLines = 4
            gravity = Gravity.TOP or Gravity.START
            setTextColor(Color.WHITE)
            setHintTextColor(Color.rgb(125, 136, 166))
            setPadding(dp(14), dp(12), dp(14), dp(12))
            setBackgroundColor(Color.rgb(28, 32, 54))
            setText("A chicken driving a car on the moon while eating a giant pizza.")
            textDirection = View.TEXT_DIRECTION_LTR
        }
        page.addView(
            promptInput,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(14) }
        )

        addLabel(page, "CHAOS LEVEL")
        chaosLabel = addValueLabel(page, "85%")
        chaosSeek = SeekBar(this).apply {
            max = 100
            progress = 85
            progressTintList = android.content.res.ColorStateList.valueOf(Color.rgb(255, 87, 125))
            thumbTintList = android.content.res.ColorStateList.valueOf(Color.rgb(255, 87, 125))
        }
        page.addView(chaosSeek)
        chaosSeek.setOnSeekBarChangeListener(seekListener { value ->
            chaosLabel.text = "$value% - " + chaosDescription(value)
            preview.chaos = value
            preview.invalidate()
        })
        chaosLabel.text = "85% - Maximum weirdness"

        addLabel(page, "VIDEO LENGTH")
        durationLabel = addValueLabel(page, "6 seconds")
        durationSeek = SeekBar(this).apply {
            max = 8
            progress = 2
            progressTintList = android.content.res.ColorStateList.valueOf(Color.rgb(104, 215, 190))
            thumbTintList = android.content.res.ColorStateList.valueOf(Color.rgb(104, 215, 190))
        }
        page.addView(durationSeek)
        durationSeek.setOnSeekBarChangeListener(seekListener { value ->
            val seconds = value + 4
            durationLabel.text = "$seconds seconds"
        })

        createButton = Button(this).apply {
            text = "CREATE WEIRD VIDEO"
            isAllCaps = false
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.rgb(14, 20, 34))
            background = roundedBackground(Color.rgb(104, 215, 190), dp(14).toFloat())
            setPadding(dp(12), dp(7), dp(12), dp(7))
        }
        page.addView(
            createButton,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(54)
            ).apply { topMargin = dp(15) }
        )

        statusLabel = TextView(this).apply {
            text = sceneModel?.let { "Learned model loaded: " + it.trainingSamples + " synthetic examples." }
                ?: "Model asset not found. Using the built-in demo motion generator."
            textSize = 12f
            setTextColor(Color.rgb(156, 166, 194))
            setPadding(dp(2), dp(10), dp(2), dp(4))
        }
        page.addView(statusLabel)

        openButton = Button(this).apply {
            text = "OPEN LAST VIDEO"
            isAllCaps = false
            visibility = View.GONE
            setOnClickListener { openLastVideo() }
        }
        page.addView(openButton)

        val scroll = ScrollView(this).apply {
            isFillViewport = true
            addView(page)
        }
        setContentView(scroll)

        promptInput.addTextChangedListener(SimpleTextWatcher {
            preview.prompt = it
            preview.invalidate()
        })

        createButton.setOnClickListener { createVideo() }
    }

    private fun createVideo() {
        val prompt = promptInput.text?.toString()?.trim().orEmpty()
        if (prompt.isBlank()) {
            promptInput.error = "Write a video idea in English first."
            return
        }
        if (prompt.length > 240) {
            promptInput.error = "Keep your idea under 240 characters."
            return
        }

        val chaos = chaosSeek.progress
        val duration = durationSeek.progress + 4
        preview.prompt = prompt
        preview.chaos = chaos
        createButton.isEnabled = false
        openButton.visibility = View.GONE
        val generationSeed = System.nanoTime()
        preview.generationSeed = generationSeed
        preview.invalidate()
        statusLabel.text = "The neural scene model is creating new frame layouts..."
        worker.execute {
            try {
                val result = VideoExporter.export(this, prompt, chaos, duration, sceneModel, generationSeed) { progress ->
                    runOnUiThread {
                        statusLabel.text = "Neural frame generation and MP4 encoding... $progress%"
                    }
                }
                runOnUiThread {
                    lastVideoUri = result.uri
                    lastVideoPath = result.savedPath
                    createButton.isEnabled = true
                    openButton.visibility = View.VISIBLE
                    statusLabel.text = "Video created! Saved to " + result.savedPath
                    Toast.makeText(this, "Your weird video is ready.", Toast.LENGTH_LONG).show()
                }
            } catch (error: Exception) {
                runOnUiThread {
                    createButton.isEnabled = true
                    statusLabel.text = "Video creation failed: " + (error.message ?: "Unknown error")
                }
            }
        }
    }

    private fun openLastVideo() {
        val uri = lastVideoUri
        if (uri == null) {
            Toast.makeText(this, lastVideoPath ?: "No video found.", Toast.LENGTH_LONG).show()
            return
        }
        try {
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "video/mp4")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(intent)
        } catch (_: ActivityNotFoundException) {
            Toast.makeText(this, "No video player is installed.", Toast.LENGTH_LONG).show()
        }
    }

    private fun addLabel(parent: LinearLayout, value: String) {
        parent.addView(TextView(this).apply {
            text = value
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.rgb(104, 215, 190))
            setPadding(dp(2), dp(2), dp(2), dp(2))
        })
    }

    private fun addValueLabel(parent: LinearLayout, value: String): TextView {
        return TextView(this).apply {
            text = value
            textSize = 12f
            setTextColor(Color.rgb(216, 222, 241))
            parent.addView(this)
        }
    }

    private fun seekListener(onValue: (Int) -> Unit): SeekBar.OnSeekBarChangeListener =
        object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                onValue(progress)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
        }

    private fun chaosDescription(value: Int): String = when {
        value < 20 -> "Mostly normal"
        value < 45 -> "A little strange"
        value < 70 -> "Very weird"
        else -> "Maximum weirdness"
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
