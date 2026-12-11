package com.chao.scenbox.ai

import java.util.Random
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Stable Diffusion noise schedulers, matching Hugging Face
 * `diffusers.DPMSolverMultistepScheduler` and Qualcomm AI Hub's
 * `qai_hub_models` SD 1.5 / ControlNet Canny pipelines.
 *
 * Adapted from the verified reference implementation
 * carrycooldude/On-Device-Image-Generation (scheduler/DiffusionScheduler.kt),
 * same math, re-packaged for this app.
 *
 * Default is DPM-Solver++ 2M Multistep — it gives good images in ~12-20
 * steps, which is why the rough preview (4 steps) is followed by a
 * refining run instead of starting over. Euler Discrete is kept as the
 * alternative the AI Hub binaries were calibrated against.
 */
enum class SchedulerKind { DPM_SOLVER_MULTISTEP, EULER_DISCRETE }

class DiffusionScheduler(
    private val schedulerKind: SchedulerKind = SchedulerKind.DPM_SOLVER_MULTISTEP,
    private val numTrainTimesteps: Int = 1000,
    betaStart: Float = 0.00085f,
    betaEnd: Float = 0.012f,
    private val predictionType: String = "epsilon",
) {
    private val betas: FloatArray = FloatArray(numTrainTimesteps)
    private val alphas: FloatArray = FloatArray(numTrainTimesteps)
    private val alphasCumprod: FloatArray = FloatArray(numTrainTimesteps)

    var timesteps: IntArray = intArrayOf()
        private set

    private var sigmas: FloatArray = floatArrayOf()
    private val modelOutputs = ArrayList<FloatArray>()

    /**
     * The model's estimate of the FINAL clean latent (x0) at the last
     * [step]. Decoding this gives a clean, if soft, picture of where the
     * run is heading — much better for the rough / refining previews
     * than decoding the still-noisy current latent, which at step 4 of
     * 12 is mostly noise. Free: the solver computes it anyway.
     */
    var lastDenoised: FloatArray? = null
        private set

    val initNoiseSigma: Float
        get() = if (schedulerKind == SchedulerKind.EULER_DISCRETE && sigmas.isNotEmpty()) {
            sigmas[0]
        } else {
            1.0f
        }

    init {
        // Scaled linear beta schedule: linspace(sqrt(beta_start), sqrt(beta_end), 1000)^2
        val startSqrt = sqrt(betaStart.toDouble())
        val endSqrt = sqrt(betaEnd.toDouble())
        var cumprod = 1.0
        for (i in 0 until numTrainTimesteps) {
            val fraction = i.toDouble() / (numTrainTimesteps - 1).toDouble()
            val beta = (startSqrt + fraction * (endSqrt - startSqrt)).pow(2.0)
            val alpha = 1.0 - beta
            cumprod *= alpha
            betas[i] = beta.toFloat()
            alphas[i] = alpha.toFloat()
            alphasCumprod[i] = cumprod.toFloat()
        }
    }

    fun setTimesteps(numInferenceSteps: Int) {
        modelOutputs.clear()
        lastDenoised = null
        val steps = numInferenceSteps.coerceIn(1, numTrainTimesteps)
        // Matches HF: np.linspace(0, num_train_timesteps - 1, steps + 1).round()[::-1][:-1]
        timesteps = IntArray(steps) { idx ->
            val ratio = idx.toDouble() / steps.toDouble()
            ((numTrainTimesteps - 1) * (1.0 - ratio)).roundToInt().coerceIn(0, numTrainTimesteps - 1)
        }
        sigmas = FloatArray(steps + 1) { idx ->
            if (idx < steps) {
                val t = timesteps[idx]
                val acp = alphasCumprod[t].coerceIn(1e-6f, 0.999999f)
                sqrt((1.0f - acp) / acp)
            } else {
                0.0f
            }
        }
    }

    private fun sigmaToAlphaSigmaT(sigma: Float): Pair<Float, Float> {
        val alphaT = (1.0 / sqrt((sigma * sigma + 1.0f).toDouble())).toFloat()
        val sigmaT = sigma * alphaT
        return alphaT to sigmaT
    }

    /** Scales the model input latent for schedulers that need sigma scaling (Euler). */
    fun scaleModelInput(sample: FloatArray, stepIndex: Int): FloatArray {
        if (schedulerKind != SchedulerKind.EULER_DISCRETE) {
            return sample.copyOf()
        }
        val sigma = sigmas[stepIndex]
        val scale = 1.0f / sqrt(sigma * sigma + 1.0f)
        return FloatArray(sample.size) { i -> sample[i] * scale }
    }

    /** One reverse-diffusion denoising step. */
    fun step(modelOutput: FloatArray, stepIndex: Int, sample: FloatArray): FloatArray {
        return when (schedulerKind) {
            SchedulerKind.DPM_SOLVER_MULTISTEP -> stepDpmSolverMultistep(modelOutput, stepIndex, sample)
            SchedulerKind.EULER_DISCRETE -> stepEulerDiscrete(modelOutput, stepIndex, sample)
        }
    }

    private fun stepDpmSolverMultistep(
        modelOutput: FloatArray,
        stepIndex: Int,
        sample: FloatArray,
    ): FloatArray {
        val sigmaCur = sigmas[stepIndex]
        val sigmaNext = sigmas[stepIndex + 1]
        val (alphaS0, sigmaS0) = sigmaToAlphaSigmaT(sigmaCur)
        val x0Pred = if (predictionType == "v_prediction") {
            FloatArray(sample.size) { i -> alphaS0 * sample[i] - sigmaS0 * modelOutput[i] }
        } else {
            FloatArray(sample.size) { i -> (sample[i] - sigmaS0 * modelOutput[i]) / alphaS0 }
        }
        modelOutputs.add(x0Pred)
        lastDenoised = x0Pred
        if (modelOutputs.size > 2) {
            modelOutputs.removeAt(0)
        }
        // Final step where sigma_t == 0: x_t = x0_pred directly.
        if (stepIndex == timesteps.lastIndex || sigmaNext <= 0.0f) {
            return x0Pred
        }
        val (alphaT, sigmaT) = sigmaToAlphaSigmaT(sigmaNext)
        val lambdaT = ln(alphaT.toDouble()) - ln(sigmaT.toDouble())
        val lambdaS0 = ln(alphaS0.toDouble()) - ln(sigmaS0.toDouble())
        val h = (lambdaT - lambdaS0).toFloat()
        val sigmaRatio = sigmaT / sigmaS0
        val expMinusH = exp(-h.toDouble()).toFloat()
        val coeff = alphaT * (1.0f - expMinusH)
        val result = FloatArray(sample.size)
        if (modelOutputs.size == 1 || stepIndex == 0) {
            for (i in sample.indices) {
                result[i] = sigmaRatio * sample[i] + coeff * x0Pred[i]
            }
        } else {
            // Second-order multistep DPM-Solver++ (2M midpoint), matching HF diffusers.
            val sigmaPrev = sigmas[stepIndex - 1]
            val (alphaS1, sigmaS1) = sigmaToAlphaSigmaT(sigmaPrev)
            val lambdaS1 = ln(alphaS1.toDouble()) - ln(sigmaS1.toDouble())
            val h0 = (lambdaS0 - lambdaS1).toFloat()
            val r0 = h0 / h
            val m0 = modelOutputs[modelOutputs.size - 1]
            val m1 = modelOutputs[modelOutputs.size - 2]
            for (i in sample.indices) {
                val d0 = m0[i]
                val d1 = (1.0f / r0) * (m0[i] - m1[i])
                result[i] = sigmaRatio * sample[i] + coeff * d0 + 0.5f * coeff * d1
            }
        }
        return result
    }

    private fun stepEulerDiscrete(
        modelOutput: FloatArray,
        stepIndex: Int,
        sample: FloatArray,
    ): FloatArray {
        val sigma = sigmas[stepIndex]
        val sigmaNext = sigmas[stepIndex + 1]
        val dt = sigmaNext - sigma
        lastDenoised = FloatArray(sample.size) { i -> sample[i] - sigma * modelOutput[i] }
        return FloatArray(sample.size) { i -> sample[i] + modelOutput[i] * dt }
    }

    /**
     * img2img start: [x0] (the encoded colour painting) noised to the level
     * of step [startIndex], so denoising picks up from there. Same seeded
     * noise as [createInitialLatents].
     */
    fun createImg2ImgLatents(x0: FloatArray, startIndex: Int, seed: Long): FloatArray {
        val rng = Random(seed)
        val sigma = sigmas[startIndex.coerceIn(0, timesteps.lastIndex)]
        return if (schedulerKind == SchedulerKind.EULER_DISCRETE) {
            FloatArray(x0.size) { i -> x0[i] + sigma * rng.nextGaussian().toFloat() }
        } else {
            val (alphaT, sigmaT) = sigmaToAlphaSigmaT(sigma)
            FloatArray(x0.size) { i -> alphaT * x0[i] + sigmaT * rng.nextGaussian().toFloat() }
        }
    }

    /** Initial Gaussian latent noise of [size], seeded. */
    fun createInitialLatents(size: Int, seed: Long): FloatArray {
        val rng = Random(seed)
        val scale = initNoiseSigma
        return FloatArray(size) {
            (rng.nextGaussian() * scale).toFloat()
        }
    }
}
