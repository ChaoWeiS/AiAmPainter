package com.chao.scenbox.ai

import android.graphics.Bitmap
import com.chao.scenbox.scene.Scene

/**
 * The AI generation contract. Everything the UI needs is here; the
 * NPU implementation is QnnDiffusionEngine.kt (implemented —
 * untested on device yet, see that file).
 *
 * Pipeline (Chao's rule — rough first, detail only when settled):
 *   1. ROUGH: 512x512, preview after step 4 (~0.8 s lab time). Composition only.
 *   2. REFINING: progressively more steps / detail while the layout is
 *      still. Labelled stages: Composition -> Stone -> Roofs ->
 *      Waterfalls -> Lanterns -> Mist.
 *   3. DETAILED: full pass, only on demand (button) or after the layout
 *      has been still for a few seconds.
 *   Any box move / rotate / lift CANCELS refining and restarts at ROUGH.
 *   Camera orbit / pan / zoom does NOT cancel it (the scene is unchanged).
 *
 * This is exactly how diffusion works internally: it starts as a rough,
 * noisy sketch and sharpens step by step — so showing the intermediate
 * steps is free, not a separate feature.
 */
enum class GenerationStage { IDLE, ROUGH, REFINING, DETAILED, STOPPED, ERROR }

data class GenerationRequest(
    /** The 3D scene, when the request came from the box editor; null for the sketch pad. */
    val scene: Scene? = null,
    /** ControlNet hint, 512x512, white edges on black: the sketch strokes,
     *  or the Canny map of the 3D boxes (ControlNetConditioning). */
    val cannyHint: Bitmap,
    val prompt: String,
    val negativePrompt: String = "text, subtitles, modern clothes, cars, fast cuts, dialogue, harsh daylight, saturated colours, cartoon",
    val seed: Long = 0L,
    /**
     * How strongly the picture follows the lines (ControlNet residual
     * scale), and for what fraction of the steps. 1.0 / 1.0 = copy every
     * stroke as an edge (the first Pad test looked like ink hatching);
     * lower lets the model paint freely once the layout is set.
     */
    val controlStrength: Float = 0.7f,
    val controlEnd: Float = 0.6f,
    /**
     * img2img: the colour painting the AI starts from (512x512), and how
     * much of it to keep (0 = start from pure noise as before, 1 = keep
     * the colours as much as the engine allows). Needs the colour encoder
     * (sdxs_512/encoder); without it the colours are ignored.
     */
    val colourImage: Bitmap? = null,
    val colourKeep: Float = 0f,
)

data class GenerationProgress(
    val stage: GenerationStage,
    val step: Int,
    val totalSteps: Int,
    val stageLabel: String, // e.g. "Stone texture"
    val preview: Bitmap?,   // intermediate image, null until first step decodes
)

interface DiffusionEngine {
    val isReady: Boolean
    val statusMessage: String // e.g. "Models missing: stable_diffusion_v1_5" — shown in UI

    /** After a failed load: native libs found + the NPU's own log lines,
     *  for Chao to share. Null when there's nothing to report. */
    val diagnostics: String? get() = null

    /** Load sessions (text encoder, UNet, ControlNet, VAE). Suspends; may take seconds. */
    suspend fun load()

    /**
     * Run one generation. Emits progress; the caller displays each preview.
     * Must be cancellable (a box move cancels it) and must run off the UI thread.
     * Throws if models are missing — callers must check [isReady] first.
     */
    suspend fun generate(
        request: GenerationRequest,
        roughSteps: Int = 4,
        fullSteps: Int = 20,
        onProgress: (GenerationProgress) -> Unit,
    ): Bitmap

    fun release()
}
