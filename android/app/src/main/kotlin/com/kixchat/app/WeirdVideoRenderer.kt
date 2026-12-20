package com.kixchat.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

internal class WeirdPreviewView(context: Context) : View(context) {
    var prompt: String = ""
    var chaos: Int = 85

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val elapsed = (System.currentTimeMillis() % 600_000L) / 1000f
        WeirdVideoRenderer.render(canvas, width.toFloat(), height.toFloat(), prompt, chaos, elapsed)
        postInvalidateDelayed(40L)
    }
}

internal object WeirdVideoRenderer {
    private const val SCENE_WIDTH = 360f
    private const val SCENE_HEIGHT = 640f
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)

    fun render(
        target: Canvas,
        width: Float,
        height: Float,
        prompt: String,
        chaos: Int,
        timeSeconds: Float
    ) {
        if (width <= 0f || height <= 0f) return
        target.save()
        target.scale(width / SCENE_WIDTH, height / SCENE_HEIGHT)

        paint.shader = android.graphics.LinearGradient(
            0f, 0f, SCENE_WIDTH, SCENE_HEIGHT,
            intArrayOf(Color.rgb(30, 24, 69), Color.rgb(79, 35, 88), Color.rgb(20, 35, 60)),
            null,
            android.graphics.Shader.TileMode.CLAMP
        )
        target.drawRect(0f, 0f, SCENE_WIDTH, SCENE_HEIGHT, paint)
        paint.shader = null

        val stableRandom = Random(prompt.hashCode())
        paint.color = Color.rgb(255, 244, 174)
        repeat(42) {
            val x = stableRandom.nextFloat() * SCENE_WIDTH
            val y = stableRandom.nextFloat() * 420f
            val radius = 1f + stableRandom.nextFloat() * 2f
            target.drawCircle(x, y, radius, paint)
        }

        paint.color = Color.rgb(255, 218, 90)
        target.drawCircle(282f, 112f, 48f + sin(timeSeconds) * 5f, paint)
        paint.color = Color.rgb(247, 126, 130)
        target.drawCircle(294f, 102f, 7f, paint)
        target.drawCircle(270f, 126f, 5f, paint)

        val ground = Path().apply {
            moveTo(0f, 500f)
            lineTo(100f, 470f + sin(timeSeconds) * 12f)
            lineTo(250f, 510f)
            lineTo(360f, 480f)
            lineTo(360f, 640f)
            lineTo(0f, 640f)
            close()
        }
        paint.color = Color.rgb(42, 112, 105)
        target.drawPath(ground, paint)

        val subject = identifySubject(prompt)
        val x = 180f + sin(timeSeconds * 1.8f) * (28f + chaos * 0.55f)
        val y = 335f + cos(timeSeconds * 2.4f) * (12f + chaos * 0.30f)
        val angle = sin(timeSeconds * 3.1f) * (8f + chaos * 0.9f)
        target.save()
        target.rotate(angle, x, y)
        drawSubject(target, subject, x, y, timeSeconds)
        target.restore()

        drawFloatingObject(target, timeSeconds, chaos)

        val chaosRandom = Random(prompt.hashCode().toLong() + (timeSeconds * 9f).toLong())
        val glitches = chaos / 5
        repeat(glitches) { index ->
            val gx = chaosRandom.nextFloat() * 340f
            val gy = 80f + chaosRandom.nextFloat() * 470f
            val gw = 7f + chaosRandom.nextFloat() * (8f + chaos)
            val gh = 2f + chaosRandom.nextFloat() * 8f
            paint.color = when (index % 4) {
                0 -> Color.argb(190, 255, 63, 115)
                1 -> Color.argb(180, 62, 231, 219)
                2 -> Color.argb(160, 255, 228, 92)
                else -> Color.argb(170, 255, 255, 255)
            }
            target.drawRect(gx, gy, (gx + gw).coerceAtMost(360f), gy + gh, paint)
        }

        paint.color = Color.WHITE
        paint.typeface = Typeface.create("sans-serif-black", Typeface.BOLD)
        paint.textAlign = Paint.Align.CENTER
        paint.textSize = 17f
        target.drawText("THIS MAKES NO SENSE", 180f, 45f, paint)
        paint.textSize = 12f
        target.drawText("A VERY BAD IDEA GENERATOR", 180f, 64f, paint)
        paint.textSize = 21f
        target.drawText(
            when ((timeSeconds.toInt() / 2) % 4) {
                0 -> "WHY IS IT FLYING?"
                1 -> "PHYSICS LEFT THE CHAT"
                2 -> "PLEASE STOP"
                else -> "100% WRONG"
            },
            180f,
            585f,
            paint
        )
        paint.textSize = 10f
        target.drawText(prompt.take(42).uppercase(), 180f, 610f, paint)
        target.restore()
    }

    private fun identifySubject(prompt: String): String {
        val text = prompt.lowercase()
        return when {
            "chicken" in text || "hen" in text -> "CHICKEN"
            "cat" in text || "kitten" in text -> "CAT"
            "dog" in text || "puppy" in text -> "DOG"
            "car" in text || "truck" in text -> "CAR"
            "pizza" in text -> "PIZZA"
            "banana" in text -> "BANANA"
            "fish" in text -> "FISH"
            "robot" in text -> "ROBOT"
            else -> "ALIEN POTATO"
        }
    }

    private fun drawSubject(canvas: Canvas, subject: String, x: Float, y: Float, time: Float) {
        when (subject) {
            "CHICKEN" -> drawChicken(canvas, x, y)
            "CAT" -> drawCat(canvas, x, y, Color.rgb(255, 170, 108))
            "DOG" -> drawCat(canvas, x, y, Color.rgb(171, 123, 91))
            "CAR" -> drawCar(canvas, x, y)
            "PIZZA" -> drawPizza(canvas, x, y)
            "BANANA" -> drawBanana(canvas, x, y)
            "FISH" -> drawFish(canvas, x, y)
            "ROBOT" -> drawRobot(canvas, x, y)
            else -> drawPotato(canvas, x, y, time)
        }
    }

    private fun drawChicken(canvas: Canvas, x: Float, y: Float) {
        paint.color = Color.rgb(255, 229, 116)
        canvas.drawOval(x - 72f, y - 50f, x + 65f, y + 62f, paint)
        canvas.drawCircle(x + 45f, y - 60f, 44f, paint)
        paint.color = Color.rgb(236, 69, 89)
        canvas.drawCircle(x + 23f, y - 105f, 15f, paint)
        canvas.drawCircle(x + 47f, y - 111f, 14f, paint)
        canvas.drawCircle(x + 69f, y - 101f, 12f, paint)
        val beak = Path().apply {
            moveTo(x + 81f, y - 56f)
            lineTo(x + 119f, y - 39f)
            lineTo(x + 80f, y - 27f)
            close()
        }
        paint.color = Color.rgb(255, 130, 45)
        canvas.drawPath(beak, paint)
        paint.color = Color.BLACK
        canvas.drawCircle(x + 58f, y - 72f, 5f, paint)
        paint.strokeWidth = 8f
        canvas.drawLine(x - 28f, y + 55f, x - 39f, y + 96f, paint)
        canvas.drawLine(x + 25f, y + 56f, x + 37f, y + 94f, paint)
    }

    private fun drawCat(canvas: Canvas, x: Float, y: Float, color: Int) {
        paint.color = color
        canvas.drawOval(x - 72f, y - 30f, x + 54f, y + 72f, paint)
        canvas.drawCircle(x + 30f, y - 69f, 48f, paint)
        val ears = Path().apply {
            moveTo(x - 2f, y - 98f); lineTo(x + 4f, y - 151f); lineTo(x + 34f, y - 111f)
            moveTo(x + 37f, y - 111f); lineTo(x + 83f, y - 146f); lineTo(x + 75f, y - 91f)
        }
        canvas.drawPath(ears, paint)
        paint.color = Color.BLACK
        canvas.drawCircle(x + 15f, y - 75f, 5f, paint)
        canvas.drawCircle(x + 54f, y - 75f, 5f, paint)
        canvas.drawCircle(x + 35f, y - 50f, 5f, paint)
        paint.strokeWidth = 3f
        canvas.drawLine(x - 20f, y - 52f, x - 65f, y - 62f, paint)
        canvas.drawLine(x - 20f, y - 42f, x - 67f, y - 35f, paint)
    }

    private fun drawCar(canvas: Canvas, x: Float, y: Float) {
        paint.color = Color.rgb(255, 64, 105)
        canvas.drawRoundRect(RectF(x - 100f, y - 35f, x + 100f, y + 45f), 20f, 20f, paint)
        paint.color = Color.rgb(102, 232, 225)
        canvas.drawRoundRect(RectF(x - 47f, y - 88f, x + 50f, y - 25f), 20f, 20f, paint)
        paint.color = Color.rgb(25, 28, 39)
        canvas.drawCircle(x - 60f, y + 48f, 25f, paint)
        canvas.drawCircle(x + 61f, y + 48f, 25f, paint)
        paint.color = Color.WHITE
        canvas.drawCircle(x - 60f, y + 48f, 9f, paint)
        canvas.drawCircle(x + 61f, y + 48f, 9f, paint)
        paint.color = Color.YELLOW
        canvas.drawCircle(x + 78f, y - 4f, 8f, paint)
    }

    private fun drawPizza(canvas: Canvas, x: Float, y: Float) {
        val slice = Path().apply {
            moveTo(x - 95f, y - 74f)
            lineTo(x + 107f, y - 23f)
            lineTo(x - 35f, y + 112f)
            close()
        }
        paint.color = Color.rgb(244, 188, 72)
        canvas.drawPath(slice, paint)
        paint.color = Color.rgb(219, 68, 64)
        canvas.drawCircle(x - 15f, y - 22f, 13f, paint)
        canvas.drawCircle(x + 35f, y + 8f, 12f, paint)
        canvas.drawCircle(x - 30f, y + 33f, 11f, paint)
    }

    private fun drawBanana(canvas: Canvas, x: Float, y: Float) {
        val shape = Path().apply {
            moveTo(x - 72f, y + 55f)
            cubicTo(x - 14f, y + 118f, x + 88f, y + 50f, x + 80f, y - 88f)
            cubicTo(x + 40f, y + 30f, x + 1f, y + 66f, x - 72f, y + 55f)
            close()
        }
        paint.color = Color.rgb(255, 222, 55)
        canvas.drawPath(shape, paint)
        paint.color = Color.rgb(117, 80, 31)
        canvas.drawCircle(x + 75f, y - 87f, 9f, paint)
        canvas.drawCircle(x - 73f, y + 55f, 9f, paint)
        paint.color = Color.BLACK
        canvas.drawCircle(x - 10f, y + 9f, 5f, paint)
        canvas.drawCircle(x + 27f, y + 1f, 5f, paint)
    }

    private fun drawFish(canvas: Canvas, x: Float, y: Float) {
        paint.color = Color.rgb(73, 207, 224)
        canvas.drawOval(x - 86f, y - 46f, x + 86f, y + 54f, paint)
        val tail = Path().apply {
            moveTo(x - 77f, y)
            lineTo(x - 130f, y - 48f)
            lineTo(x - 130f, y + 47f)
            close()
        }
        canvas.drawPath(tail, paint)
        paint.color = Color.WHITE
        canvas.drawCircle(x + 49f, y - 12f, 15f, paint)
        paint.color = Color.BLACK
        canvas.drawCircle(x + 54f, y - 12f, 7f, paint)
    }

    private fun drawRobot(canvas: Canvas, x: Float, y: Float) {
        paint.color = Color.rgb(161, 179, 202)
        canvas.drawRoundRect(RectF(x - 66f, y - 106f, x + 66f, y + 52f), 18f, 18f, paint)
        paint.color = Color.rgb(83, 231, 212)
        canvas.drawCircle(x - 28f, y - 53f, 12f, paint)
        canvas.drawCircle(x + 28f, y - 53f, 12f, paint)
        paint.color = Color.rgb(30, 35, 51)
        canvas.drawRoundRect(RectF(x - 31f, y - 12f, x + 32f, y + 7f), 8f, 8f, paint)
        paint.strokeWidth = 8f
        canvas.drawLine(x - 64f, y - 42f, x - 105f, y + 13f, paint)
        canvas.drawLine(x + 64f, y - 42f, x + 109f, y + 22f, paint)
    }

    private fun drawPotato(canvas: Canvas, x: Float, y: Float, time: Float) {
        paint.color = Color.rgb(197, 143, 83)
        canvas.drawOval(x - 88f, y - 88f, x + 88f, y + 92f, paint)
        paint.color = Color.BLACK
        canvas.drawCircle(x - 31f, y - 19f, 8f, paint)
        canvas.drawCircle(x + 32f, y - 19f, 8f, paint)
        paint.strokeWidth = 5f
        canvas.drawArc(x - 27f, y - 2f, x + 28f, y + 45f, 10f, 155f, false, paint)
        paint.textSize = 11f
        canvas.drawText("HELP", x, y + 128f + sin(time) * 9f, paint)
    }

    private fun drawFloatingObject(canvas: Canvas, time: Float, chaos: Int) {
        val fx = 60f + cos(time * 1.5f) * (20f + chaos)
        val fy = 215f + sin(time * 2.2f) * 35f
        canvas.save()
        canvas.rotate(time * 73f, fx, fy)
        paint.color = Color.rgb(111, 245, 185)
        canvas.drawRect(fx - 21f, fy - 21f, fx + 21f, fy + 21f, paint)
        paint.color = Color.BLACK
        canvas.drawCircle(fx - 8f, fy - 5f, 3f, paint)
        canvas.drawCircle(fx + 8f, fy - 5f, 3f, paint)
        canvas.restore()
    }
}
