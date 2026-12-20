package com.kixchat.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.view.View
import java.util.Random
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

internal class WeirdPreviewView(
    context: Context,
    private val sceneModel: NeuralSceneModel?
) : View(context) {
    var prompt: String = ""
    var chaos: Int = 85
    var generationSeed: Long = System.nanoTime()

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val elapsed = (System.currentTimeMillis() % 600_000L) / 1000f
        WeirdVideoRenderer.render(
            canvas, width.toFloat(), height.toFloat(), prompt, chaos,
            elapsed, sceneModel, generationSeed
        )
        postInvalidateDelayed(40L)
    }
}

internal object WeirdVideoRenderer {
    private const val SCENE_WIDTH = 360f
    private const val SCENE_HEIGHT = 640f

    fun render(
        target: Canvas,
        width: Float,
        height: Float,
        prompt: String,
        chaos: Int,
        timeSeconds: Float,
        model: NeuralSceneModel?,
        seed: Long
    ) {
        if (width <= 0f || height <= 0f) return
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        target.save()
        target.scale(width / SCENE_WIDTH, height / SCENE_HEIGHT)

        val actorStates = Array(4) { actor ->
            model?.predict(prompt, timeSeconds, chaos, actor, seed)
                ?: fallbackState(actor, timeSeconds, chaos, seed)
        }
        val firstHue = hue(actorStates[0][4])
        val secondHue = hue(actorStates[1][4] + 0.28f)
        val thirdHue = hue(actorStates[2][4] + 0.55f)
        val top = Color.HSVToColor(floatArrayOf(firstHue, 0.58f, 0.22f))
        val middle = Color.HSVToColor(floatArrayOf(secondHue, 0.65f, 0.34f))
        val bottom = Color.HSVToColor(floatArrayOf(thirdHue, 0.60f, 0.19f))
        paint.shader = LinearGradient(
            0f, 0f, SCENE_WIDTH, SCENE_HEIGHT,
            intArrayOf(top, middle, bottom), null, Shader.TileMode.CLAMP
        )
        target.drawRect(0f, 0f, SCENE_WIDTH, SCENE_HEIGHT, paint)
        paint.shader = null

        val stars = Random(seed xor 0x13579BDFL)
        paint.color = Color.argb(210, 255, 250, 220)
        repeat(55) {
            val x = stars.nextFloat() * SCENE_WIDTH
            val y = stars.nextFloat() * 470f
            target.drawCircle(x, y, 0.7f + stars.nextFloat() * 1.8f, paint)
        }

        val planetHue = hue(actorStates[3][4])
        paint.color = Color.HSVToColor(floatArrayOf(planetHue, 0.65f, 0.94f))
        val planetX = 55f + actorStates[3][0] * 24f
        val planetY = 130f + actorStates[3][1] * 22f
        target.drawCircle(planetX, planetY, 36f + actorStates[3][2] * 8f, paint)
        paint.color = Color.argb(80, 255, 255, 255)
        target.drawOval(planetX - 48f, planetY - 9f, planetX + 48f, planetY + 8f, paint)

        val ground = Path().apply {
            moveTo(0f, 505f)
            lineTo(82f, 480f + sin(timeSeconds * 0.7f) * 12f)
            lineTo(190f, 514f + cos(timeSeconds * 0.6f) * 11f)
            lineTo(285f, 478f + sin(timeSeconds * 0.9f) * 10f)
            lineTo(360f, 500f)
            lineTo(360f, 640f)
            lineTo(0f, 640f)
            close()
        }
        paint.color = Color.HSVToColor(floatArrayOf(secondHue, 0.55f, 0.35f))
        target.drawPath(ground, paint)

        for (actor in 0 until 4) {
            val values = actorStates[actor]
            val x = 180f + values[0] * 145f
            val y = 315f + values[1] * 205f
            val scale = (0.60f + (values[2] + 1f) * 0.25f).coerceIn(0.42f, 1.18f)
            val rotation = values[3] * 168f
            target.save()
            target.translate(x, y)
            target.rotate(rotation)
            target.scale(scale, scale)
            drawCreature(target, paint, values, actor, timeSeconds)
            target.restore()

            val orbit = 35f + values[13] * 24f
            val orbitAngle = timeSeconds * (1.2f + values[12] * 1.5f) + actor * 2.1f
            val objectX = x + cos(orbitAngle) * orbit
            val objectY = y + sin(orbitAngle * 1.3f) * orbit * 0.55f
            paint.color = Color.HSVToColor(floatArrayOf(hue(values[4] + 0.4f), 0.8f, 1f))
            target.drawRoundRect(
                RectF(objectX - 10f, objectY - 10f, objectX + 10f, objectY + 10f),
                3f, 3f, paint
            )
            paint.color = Color.BLACK
            target.drawCircle(objectX - 3f, objectY - 2f, 1.7f, paint)
            target.drawCircle(objectX + 3f, objectY - 2f, 1.7f, paint)
        }

        val glitches = (chaos.coerceIn(0, 100) / 4)
        val glitchRandom = Random(seed xor (timeSeconds * 12f).toLong() xor 0x2468ACE0L)
        repeat(glitches) { index ->
            val x = glitchRandom.nextFloat() * 340f
            val y = 75f + glitchRandom.nextFloat() * 485f
            val widthPart = 5f + glitchRandom.nextFloat() * (10f + chaos * 0.8f)
            paint.color = when (index % 4) {
                0 -> Color.argb(180, 255, 49, 111)
                1 -> Color.argb(175, 55, 238, 220)
                2 -> Color.argb(170, 255, 226, 80)
                else -> Color.argb(160, 255, 255, 255)
            }
            target.drawRect(x, y, (x + widthPart).coerceAtMost(360f), y + 2f + glitchRandom.nextFloat() * 8f, paint)
        }

        paint.color = Color.WHITE
        paint.typeface = Typeface.create("sans-serif-black", Typeface.BOLD)
        paint.textAlign = Paint.Align.CENTER
        paint.textSize = 18f
        target.drawText("NO LOGIC DETECTED", 180f, 45f, paint)
        paint.textSize = 11f
        target.drawText("GENERATED FROM A LEARNED MOTION MODEL", 180f, 64f, paint)
        paint.textSize = 20f
        val captions = arrayOf("THE FLOOR IS A PLANET", "WHY IS THE SKY MELTING?", "OBJECTS HAVE NO JOBS", "GRAVITY IS ON VACATION")
        target.drawText(captions[(timeSeconds.toInt() / 2) % captions.size], 180f, 585f, paint)
        paint.textSize = 10f
        target.drawText(prompt.trim().take(48).uppercase(), 180f, 612f, paint)
        target.restore()
    }

    private fun drawCreature(
        canvas: Canvas,
        paint: Paint,
        values: FloatArray,
        actor: Int,
        timeSeconds: Float
    ) {
        val bodyColor = Color.HSVToColor(floatArrayOf(
            hue(values[4]), 0.62f + values[5] * 0.22f, 0.78f + values[6] * 0.18f
        ))
        val accent = Color.HSVToColor(floatArrayOf(hue(values[4] + 0.43f), 0.72f, 1f))
        val shape = (7..10).maxByOrNull { values[it] }?.minus(7) ?: actor
        val squash = 1f + values[11] * 0.13f * sin(timeSeconds * 4f + actor)
        canvas.save()
        canvas.scale(1f / squash, squash)

        paint.style = Paint.Style.FILL
        paint.color = bodyColor
        when (shape) {
            0 -> canvas.drawOval(-62f, -54f, 62f, 58f, paint)
            1 -> canvas.drawRoundRect(RectF(-57f, -58f, 57f, 58f), 22f, 22f, paint)
            2 -> {
                val triangle = Path().apply {
                    moveTo(0f, -75f)
                    lineTo(67f, 54f)
                    lineTo(-67f, 54f)
                    close()
                }
                canvas.drawPath(triangle, paint)
            }
            else -> {
                val star = Path()
                for (point in 0 until 12) {
                    val angle = point * (PI.toFloat() / 6f)
                    val radius = if (point % 2 == 0) 69f else 45f
                    val px = cos(angle) * radius
                    val py = sin(angle) * radius
                    if (point == 0) star.moveTo(px, py) else star.lineTo(px, py)
                }
                star.close()
                canvas.drawPath(star, paint)
            }
        }
        paint.color = accent
        canvas.drawCircle(-33f, -25f, 10f + values[13] * 2f, paint)
        canvas.drawCircle(35f, 29f, 8f, paint)

        paint.color = Color.WHITE
        val eyeY = -15f + values[11] * 8f
        canvas.drawCircle(-22f, eyeY, 13f, paint)
        canvas.drawCircle(23f, eyeY - values[12] * 6f, 13f, paint)
        paint.color = Color.rgb(18, 20, 31)
        canvas.drawCircle(-19f + values[12] * 3f, eyeY, 5f, paint)
        canvas.drawCircle(25f, eyeY - values[12] * 6f, 5f, paint)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 4f
        paint.color = Color.rgb(24, 19, 37)
        canvas.drawArc(-17f, 4f, 18f, 38f, 5f, 165f, false, paint)

        val armSwing = sin(timeSeconds * (3f + values[12] * 2f) + actor) * 22f
        canvas.drawLine(-49f, 5f, -82f, 20f + armSwing, paint)
        canvas.drawLine(49f, 5f, 81f, 18f - armSwing, paint)
        canvas.drawLine(-23f, 48f, -32f, 78f + armSwing * 0.3f, paint)
        canvas.drawLine(24f, 48f, 34f, 77f - armSwing * 0.3f, paint)
        paint.style = Paint.Style.FILL
        paint.color = accent
        canvas.drawCircle(-82f, 20f + armSwing, 8f, paint)
        canvas.drawCircle(81f, 18f - armSwing, 8f, paint)
        canvas.restore()
    }

    private fun fallbackState(actor: Int, timeSeconds: Float, chaos: Int, seed: Long): FloatArray {
        val random = Random(seed xor (actor.toLong() * 991L))
        val result = FloatArray(14)
        val phase = timeSeconds * (0.7f + random.nextFloat())
        result[0] = sin(phase + actor) * 0.8f
        result[1] = cos(phase * 1.3f + actor) * 0.8f
        result[2] = random.nextFloat() * 1.4f - 0.7f
        result[3] = sin(phase * 2f) * 0.9f
        result[4] = random.nextFloat() * 2f - 1f
        result[5] = random.nextFloat() * 2f - 1f
        result[6] = random.nextFloat() * 2f - 1f
        result[7 + actor] = 1f
        result[11] = sin(phase * 2f) * (chaos / 100f)
        result[12] = cos(phase)
        result[13] = random.nextFloat() * 2f - 1f
        return result
    }

    private fun hue(value: Float): Float = ((value + 1f) * 180f) % 360f
}
