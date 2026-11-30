package com.chao.scenbox.ai

import android.content.Context
import android.graphics.Bitmap
import com.chao.scenbox.scene.Scene

/**
 * REAL NPU implementation — STUB. Do not claim this works until it is
 * tested on the Pad 8 Pro. The wiring plan below is taken from public
 * working projects (see docs/MODELS.md) and is the next build step.
 *
 * Stack (verified in the wild, not yet verified here):
 * - ONNX Runtime Android QNN EP 1.29.0:
 *     com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0
 * - Qualcomm QNN runtime 2.51.0:
 *     com.qualcomm.qti:qnn-runtime:2.51.0
 *   The QNN AAR bundles only libonnxruntime.so; the QNN runtime
 *   supplies libQnnHtp.so + FastRPC libcdsprpc.so.
 * - Session options (from the npu-lab reference project):
 *     SessionOptions.addQnn(
 *         backend_path = "<nativeLibDir>/libQnnHtp.so",
 *         htp_performance_mode = "burst")
 *     + "ep.context_enable" = "1" for on-device context caching.
 *   Unsupported ops fall back to ORT CPU automatically.
 *
 * Models (Qualcomm AI Hub, precompiled_qnn_onnx, w8a16, 512x512):
 * - stable_diffusion_v1_5  — text encoder (CLIP ViT-L/14, 768-dim),
 *   UNet, VAE decoder. HF: qualcomm/Stable-Diffusion-v1.5
 * - controlnet_canny       — ControlNet v1.1, 361M params, 1.4 GB.
 *   HF: qualcomm/ControlNet-Canny. Inputs: latent, timestep,
 *   text_emb, image_cond (Canny hint, 0..1). Outputs: 13 residuals
 *   (down_block_0..11 + mid_block) fed into the UNet.
 * - The .onnx wrapper graphs need patching for ONNX Runtime Java
 *   INT16 <-> UINT16 compatibility (see the carrycooldude
 *   On-Device-Image-Generation repo: scripts/patch_qnn_onnx_wrappers.py).
 *
 * Performance anchors from Qualcomm's own tables (8 Elite, w8a16):
 * - text encoder ~1.7 ms, UNet ~59 ms per step, ControlNet ~22 ms.
 *   So 20 steps ≈ 20 × (59 + 22) ms ≈ 1.6 s of NPU time + VAE/text
 *   overhead. That is the basis for the "rough in 1-2 s" claim —
 *   it is a measured per-step number, not a full end-to-end timing,
 *   and it has NOT been measured on Chao's tablet yet.
 *
 * OPEN DESIGN QUESTION — rough pass:
 * Stock SD 1.5 needs ~20 steps for a good image; 4 steps of it look
 * bad, not "rough". A true 1-4 step rough pass needs an SD-Turbo /
 * LCM checkpoint converted the same QNN way. Options:
 *   (a) Rough = 4-step SD-Turbo/LCM (needs that checkpoint, same export),
 *       Detail = 20-step SD 1.5 img2img refine of the rough.
 *   (b) Rough = show the SD 1.5 latent after 4 steps (decode it with
 *       the VAE each time — extra VAE cost, quality is "noisy sketch").
 * Decide after the first on-device timing run. Do NOT hard-code (a)
 * until the Turbo checkpoint is actually in hand.
 *
 * Also TODO before first run:
 * - CLIP byte-level BPE tokenizer from vocab.json + merges.txt
 *   (bundled with the AI Hub model download).
 * - w8a16 affine quantize/dequantize driven by each bundle's metadata.json.
 * - DPM-Solver++ 2M or Euler Discrete scheduler (Euler is what the
 *   AI Hub binaries were calibrated against).
 * - Sequential OrtSession lifecycles (text encoder -> UNet -> VAE)
 *   to fit in RAM; do NOT hold all sessions open at once.
 * - CPU fallback path for non-Snapdragon / if QNN session creation fails.
 */
class QnnDiffusionEngine(private val context: Context) : DiffusionEngine {

    override var isReady: Boolean = false
        private set
    override var statusMessage: String = "NPU engine not loaded (stub)"
        private set

    override suspend fun load() {
        // TODO: implement — see class doc. Steps:
        // 1. ModelManager.checkModels() — fail with a clear message if missing.
        // 2. Create OrtEnvironment, then one OrtSession per graph with
        //    SessionOptions.addQnn(...), loading from the models dir.
        // 3. Load CLIP tokenizer vocab/merges.
        // 4. Set isReady = true only after a tiny smoke inference succeeds.
        throw NotImplementedError(
            "QNN diffusion is a stub. Follow docs/MODELS.md to place the " +
                "model bundles, then implement load() per the plan in this file's doc comment."
        )
    }

    override suspend fun generate(
        request: GenerationRequest,
        roughSteps: Int,
        fullSteps: Int,
        onProgress: (GenerationProgress) -> Unit,
    ): Bitmap {
        throw NotImplementedError("QNN diffusion is a stub — see load().")
    }

    override fun release() {
        // TODO: close OrtSessions in reverse order, release OrtEnvironment.
    }
}

/** Placeholder used by the UI until the NPU engine is ready. */
class StubDiffusionEngine : DiffusionEngine {
    override val isReady: Boolean = false
    override val statusMessage: String =
        "AI generation not ready yet — models not installed. See README > Next steps."
    override suspend fun load() = Unit
    override suspend fun generate(
        request: GenerationRequest,
        roughSteps: Int,
        fullSteps: Int,
        onProgress: (GenerationProgress) -> Unit,
    ): Bitmap = throw IllegalStateException(statusMessage)
    override fun release() = Unit
}
