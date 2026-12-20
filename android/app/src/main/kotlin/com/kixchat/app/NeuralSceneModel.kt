package com.kixchat.app

import android.content.res.AssetManager
import org.json.JSONObject
import java.util.Random
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

internal class NeuralSceneModel private constructor(
    private val layers: List<DenseLayer>,
    val trainingSamples: Int,
    val trainingSteps: Int,
    val validationMse: Float
) {
    private data class DenseLayer(
        val inputSize: Int,
        val outputSize: Int,
        val weights: FloatArray,
        val bias: FloatArray
    )

    fun predict(
        prompt: String,
        timeSeconds: Float,
        chaos: Int,
        actor: Int,
        seed: Long
    ): FloatArray {
        val input = FloatArray(INPUT_SIZE)
        val tokens = TOKEN_PATTERN.findAll(prompt.lowercase()).map { it.value }.toList()
        for (token in tokens) {
            var hash = 2166136261L
            for (byte in token.toByteArray(Charsets.UTF_8)) {
                hash = hash xor (byte.toLong() and 0xffL)
                hash = (hash * 16777619L) and 0xffffffffL
            }
            val bucket = (hash % TEXT_FEATURES).toInt()
            input[bucket] += if ((hash and 0x40000000L) != 0L) -1f else 1f
        }
        val normalizer = sqrt(tokens.size.coerceAtLeast(1).toFloat())
        for (index in 0 until TEXT_FEATURES) input[index] /= normalizer

        val phase = ((timeSeconds / 6f) % 1f) * (2f * PI.toFloat())
        input[24] = sin(phase)
        input[25] = cos(phase)
        input[26] = sin(phase * 2f)
        input[27] = cos(phase * 2f)

        val actorSeed = seed xor (actor.toLong() * -7046029254386353131L)
        val random = Random(actorSeed)
        for (index in 0 until LATENT_FEATURES) {
            input[28 + index] = random.nextFloat() * 2f - 1f
        }
        input[36] = chaos.coerceIn(0, 100) / 100f
        if (actor in 0..3) input[37 + actor] = 1f

        var values = input
        for (layer in layers) {
            val next = FloatArray(layer.outputSize)
            for (outIndex in 0 until layer.outputSize) {
                var sum = layer.bias[outIndex]
                val weightOffset = outIndex * layer.inputSize
                for (inIndex in 0 until layer.inputSize) {
                    sum += layer.weights[weightOffset + inIndex] * values[inIndex]
                }
                next[outIndex] = tanh(sum)
            }
            values = next
        }
        return values
    }

    companion object {
        private const val INPUT_SIZE = 41
        private const val TEXT_FEATURES = 24
        private const val LATENT_FEATURES = 8
        private val TOKEN_PATTERN = Regex("[a-z0-9']+")

        fun loadOrNull(assets: AssetManager): NeuralSceneModel? {
            return try {
                val json = assets.open("kix_video_model.json")
                    .bufferedReader(Charsets.UTF_8).use { it.readText() }
                val root = JSONObject(json)
                require(root.getString("format") == "kix-video-motion-mlp-v1")
                require(root.getInt("schema_version") == 1)
                require(root.getInt("input_size") == INPUT_SIZE)
                require(root.getInt("output_size") == 14)
                val layerArray = root.getJSONArray("layers")
                require(layerArray.length() == 3)
                val loaded = ArrayList<DenseLayer>(layerArray.length())
                var expectedInput = INPUT_SIZE
                for (layerIndex in 0 until layerArray.length()) {
                    val item = layerArray.getJSONObject(layerIndex)
                    val inputSize = item.getInt("input_size")
                    val outputSize = item.getInt("output_size")
                    require(inputSize == expectedInput && outputSize > 0 && outputSize <= 128)
                    val weightJson = item.getJSONArray("weights")
                    val biasJson = item.getJSONArray("bias")
                    require(weightJson.length() == inputSize * outputSize)
                    require(biasJson.length() == outputSize)
                    val weights = FloatArray(weightJson.length()) { weightJson.getDouble(it).toFloat() }
                    val bias = FloatArray(biasJson.length()) { biasJson.getDouble(it).toFloat() }
                    loaded.add(DenseLayer(inputSize, outputSize, weights, bias))
                    expectedInput = outputSize
                }
                require(loaded.last().outputSize == root.getInt("output_size"))
                val training = root.getJSONObject("training")
                require(training.optBoolean("trained_from_scratch", false))
                NeuralSceneModel(
                    loaded,
                    training.optInt("samples", 0),
                    training.optInt("steps", 0),
                    training.optDouble("validation_mse", Double.NaN).toFloat()
                )
            } catch (_: Exception) {
                null
            }
        }
    }
}
