package com.chao.scenbox.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxValue
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import android.system.Os
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer

/**
 * ONNX Runtime QNN execution-provider implementation of [DiffusionEngine]
 * for Qualcomm AI Hub precompiled bundles:
 * - `stable_diffusion_v1_5` (text encoder + UNet + VAE decoder)
 * - `controlnet_canny` (ControlNet conditioning on a Canny edge map)
 *
 * Bundles pinned: v0.67.0, `precompiled_qnn_onnx`, `w8a16`,
 * QAIRT 2.51.0, built for `qualcomm-snapdragon-8-elite-for-galaxy`
 * (the plain `qualcomm-snapdragon-8-elite` chipset name was renamed
 * in ai-hub-models v0.63.0; Pad 8 Pro is SM8750 / Hexagon v79 — do
 * NOT use gen5/gen6 builds). See docs/MODELS.md for download links
 * and the patch step.
 *
 * Wiring adapted from the verified reference implementation
 * carrycooldude/On-Device-Image-Generation
 * (inference/OnnxQnnDiffusionPipeline.kt, model/QaiHubModelSpec.kt,
 *  scheduler/DiffusionScheduler.kt, tokenizer/ClipTokenizer.kt,
 *  vision/CannyEdgeDetector.kt, scripts/patch_qnn_onnx_wrappers.py),
 * which is the same stack (ORT Android QNN EP + QNN runtime) that
 * the Qualcomm bundles ship against:
 * - The patched ONNX wrappers Cast uint16 graph I/O internally, so
 *   tensors are passed as INT16 with the bits of the uint16 data and
 *   quantized via scale / zero_point from `metadata.json`. The
 *   patched graphs expose `*_i16` input/output names (verified on
 *   the downloaded v0.67.0 wrappers).
 * - `metadata.json` schema (verified on the real bundles):
 *   `model_files` is a LIST of `{filename, inputs[], outputs[]}`;
 *   each tensor has `name`, `shape`, `dtype` (`DTYPE_UINT16` /
 *   `DTYPE_INT32`) and `quantization_parameters: {scale,
 *   zero_point?}` (zero_point absent = 0). Shapes are NHWC:
 *   latent [1,64,64,4], VAE image [1,512,512,3], text_emb
 *   [1,77,768], tokens [1,77]. Graphs live in subdirs
 *   (`text_encoder_onnx/`, `unet_onnx/`, `vae_onnx/`,
 *   `controlnet_onnx/`) with a sibling `.bin` (QAIRT context) each;
 *   the VAE graph is `vae.onnx`, not `vae_decoder.onnx`.
 * - The ControlNet bundle's UNet is a DIFFERENT graph from the SD
 *   UNet: it takes the 13 `controlnet_downblock0..11` +
 *   `controlnet_midblock` inputs. This engine therefore uses the
 *   CN bundle's UNet (with its own metadata) and the SD bundle's
 *   text encoder + VAE. Using the SD UNet would silently drop the
 *   ControlNet conditioning (it declares no such inputs).
 * - Text encoder runs cond + uncond (77 tokens, BOS 49406 / EOS 49407,
 *   padded with EOS). The CLIP `vocab.json` / `merges.txt` are NOT
 *   shipped in the AI Hub bundles — they were fetched from
 *   openai/clip-vit-large-patch14 and sideloaded with the SD bundle;
 *   the tokenizer falls back to a built-in mapping if they are absent.
 * - Two UNet passes per step (uncond + cond, CFG 7.5), with ControlNet
 *   `down_block_0..11` + `mid_block` residuals fed into the matching
 *   UNet `controlnet_downblock*` / `controlnet_midblock` inputs.
 * - Scheduler is DPM-Solver++ 2M Multistep (Euler Discrete available),
 *   scaled-linear betas 0.00085 -> 0.012, 1000 train steps.
 * - VAE decode is NHWC [0, 1] -> Bitmap. The reference applies no
 *   0.18215 scaling; if preview images come out wrong-brightness,
 *   check that scaling first.
 * - `addQnn(backend_path=<nativeLibDir>/libQnnHtp.so,
 *   htp_performance_mode=burst)`. The reference sets no
 *   `ep.context_enable` option; sessions are created once and held
 *   open across generations (context caching), closed in [release].
 *   (The old scaffold TODO suggested sequential session lifecycles
 *   instead; the verified reference holds them open, so this does.)
 *
 * KNOWN RISKS (not yet tested on device — do not claim generation
 * works until a smoke test has run on the Pad):
 * - The bundles' `release_assets.json` lists ONNX Runtime 1.30.0 in
 *   `tool_versions`, while this app pins 1.29.0 (the version the
 *   reference app uses and the one that has compiled in CI runs
 *   #4/#6). If session creation fails on device with an EPContext
 *   version mismatch, the fix is to bump the ORT/QNN dependency to
 *   1.30.0 if/when it exists on Maven Central — do not bump blindly
 *   before the smoke test.
 * - Per-step timings on this page are the "For Galaxy" figures
 *   (UNet ~59 ms, ControlNet ~42 ms / step), not the Gen 5 figures
 *   the old scaffold quoted (~22 ms ControlNet). 20 steps ≈ 2.0 s
 *   NPU time + VAE/text overhead, before any session or decode cost.
 */
class QnnDiffusionEngine(
    private val context: Context,
    private val schedulerKind: SchedulerKind = SchedulerKind.DPM_SOLVER_MULTISTEP,
) : DiffusionEngine {

    override var isReady by mutableStateOf(false)
        private set

    override var statusMessage by mutableStateOf("AI engine not loaded")
        private set

    private var ortEnv: OrtEnvironment? = null
    private var sessions: Map<String, OrtSession>? = null
    private var specs: Map<String, Map<String, TensorSpec>>? = null
    private var tokenizer: ClipTokenizer? = null
    private var scheduler: DiffusionScheduler? = null

    /** Per-session input/output tensor specs, keyed by role then logical name. */
    data class TensorSpec(
        val name: String,
        val graphName: String,
        val shape: LongArray,
        val dtype: String,
        val scale: Float?,
        val zeroPoint: Int?,
    ) {
        val isU16: Boolean get() = dtype == "uint16"
        val elementCount: Long
            get() = if (shape.any { it <= 0 }) -1 else shape.fold(1L) { acc, d -> acc * d }
    }

    override suspend fun load() {
        if (isReady) return
        withContext(Dispatchers.IO) {
            try {
                val checks = ModelManager.checkModels(context)
                val missing = checks.filter { !it.present }
                if (missing.isNotEmpty()) {
                    statusMessage = "AI models not installed — editor works, generation disabled. " +
                        "Missing: ${missing.flatMap { it.missingFiles }.joinToString(", ")}"
                    Log.w(TAG, statusMessage)
                    return@withContext
                }
                val files = ModelManager.resolveModelFiles(context)
                    ?: run {
                        statusMessage = "AI models found but files could not be resolved."
                        return@withContext
                    }

                // 1. Parse metadata.json (one per model dir): per-submodel
                //    input/output specs keyed by in:<name> / out:<name>.
                //    The ControlNet bundle's UNet is the ControlNet-wired
                //    graph, so its "unet" spec wins over the SD UNet's;
                //    text encoder + VAE specs come from the SD bundle.
                val parsed = mutableMapOf<String, Map<String, TensorSpec>>()
                val baseDir = ModelManager.modelsDir(context)
                val sdDir = File(baseDir, "stable_diffusion_v1_5")
                val cnDir = File(baseDir, "controlnet_canny")
                if (sdDir != null) {
                    for ((subName, spec) in parseMetadataFile(File(sdDir, "metadata.json"))) {
                        parsed[subName] = spec
                    }
                }
                if (cnDir != null) {
                    for ((subName, spec) in parseMetadataFile(File(cnDir, "metadata.json"))) {
                        if (subName == "controlnet" || subName == "unet") {
                            parsed[subName] = spec
                        }
                    }
                }
                specs = parsed
                for ((subName, spec) in parsed) {
                    Log.i(
                        TAG,
                        "Parsed $subName: " +
                            "inputs=${spec.count { it.key.startsWith("in:") }}, " +
                            "outputs=${spec.count { it.key.startsWith("out:") }}",
                    )
                }

                // 2. Tokenizer from the real vocab/merges sideloaded with
                //    the SD bundle (falls back to a built-in mapping if
                //    they are absent — generation still runs, prompts
                //    just tokenize less precisely).
                val vocab = listOfNotNull(
                    sdDir?.let { File(it, "vocab.json") },
                    File(ModelManager.modelsDir(context), "vocab.json"),
                ).firstOrNull { it.exists() }
                val merges = listOfNotNull(
                    sdDir?.let { File(it, "merges.txt") },
                    File(ModelManager.modelsDir(context), "merges.txt"),
                ).firstOrNull { it.exists() }
                tokenizer = ClipTokenizer(vocab, merges)
                scheduler = DiffusionScheduler(schedulerKind)

                // 3. Create sessions (context caching: held open across
                //    generations, closed in release()).
                //    Session files: text encoder + VAE from the SD bundle,
                //    UNet from the ControlNet bundle (the ControlNet-wired
                //    graph), ControlNet from its own bundle.
                val env = OrtEnvironment.getEnvironment()
                ortEnv = env
                configureNativeEnvironment(context)
                val sessionFiles = mapOf(
                    "text_encoder" to files["stable_diffusion_v1_5"]?.get("text_encoder"),
                    "controlnet" to files["controlnet_canny"]?.get("controlnet"),
                    "unet" to (files["controlnet_canny"]?.get("unet")
                        ?: files["stable_diffusion_v1_5"]?.get("unet")),
                    "vae" to files["stable_diffusion_v1_5"]?.get("vae"),
                )
                val newSessions = mutableMapOf<String, OrtSession>()
                for ((subName, file) in sessionFiles) {
                    val f = file
                        ?: throw IllegalStateException("Model file missing for $subName")
                    val t0 = SystemClock.elapsedRealtime()
                    newSessions[subName] = createSession(env, f)
                    Log.i(TAG, "Session $subName created in ${SystemClock.elapsedRealtime() - t0} ms")
                }
                sessions = newSessions

                // 4. Smoke test: run the text encoder on a real prompt.
                val enc = runTextEncoder("a temple")
                Log.i(TAG, "Text-encoder smoke test OK, embedding size=${enc.size}")
                isReady = true
                statusMessage = "AI ready — NPU generation enabled"
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load QNN engine", e)
                closeSessions()
                isReady = false
                statusMessage = "AI failed to load: ${e.message ?: e.javaClass.simpleName}"
            }
        }
    }

    override fun release() {
        closeSessions()
        isReady = false
        statusMessage = "AI engine released"
    }

    private fun closeSessions() {
        runCatching { sessions?.values?.forEach { it.close() } }
        sessions = null
        specs = null
        tokenizer = null
        scheduler = null
    }

    override suspend fun generate(
        request: GenerationRequest,
        roughSteps: Int,
        fullSteps: Int,
        onProgress: (GenerationProgress) -> Unit,
    ): Bitmap = withContext(Dispatchers.IO) {
        val sess = sessions ?: throw IllegalStateException("QNN engine not loaded")
        val sp = specs ?: throw IllegalStateException("QNN metadata not loaded")
        val tok = tokenizer ?: throw IllegalStateException("Tokenizer not loaded")
        val sched = scheduler ?: throw IllegalStateException("Scheduler not loaded")

        val steps = fullSteps
        val seed = if (request.seed == 0L) DEFAULT_SEED else request.seed

        // Text embeddings: cond + uncond.
        val condEmb = runTextEncoderTokens(sess, sp, tok.encode(request.prompt))
        val uncondEmb = runTextEncoderTokens(sess, sp, tok.encode(request.negativePrompt))

        // ControlNet condition image (NHWC [1, 512, 512, 3], 0..1).
        val controlImage = CannyEdgeDetector.bitmapToControlTensor(
            request.cannyHint, channelsFirst = false,
        )

        // Latents: [1, 64, 64, 4] (NHWC) for the 512x512 SD 1.5 bundle.
        val latentElements = sp["unet"]?.get("in:latent")?.elementCount?.toInt()
            ?.takeIf { it > 0 } ?: (1 * 4 * 64 * 64)
        sched.setTimesteps(steps)
        var latents = sched.createInitialLatents(latentElements, seed)

        var lastPreview: Bitmap? = null
        for (i in 0 until steps) {
            ensureActive()
            val timestep = sched.timesteps[i]
            val modelInput = sched.scaleModelInput(latents, i)

            // Two UNet passes (uncond + cond), each with ControlNet residuals.
            val uncondOut = runUnetPass(sess, sp, modelInput, timestep, uncondEmb, controlImage)
            val condOut = runUnetPass(sess, sp, modelInput, timestep, condEmb, controlImage)
            val combined = FloatArray(condOut.size) { idx ->
                uncondOut[idx] + CFG_SCALE * (condOut[idx] - uncondOut[idx])
            }
            latents = sched.step(combined, i, latents)

            val done = i + 1
            when {
                done == roughSteps -> {
                    lastPreview = runVae(sess, sp, latents)
                    onProgress(GenerationProgress(GenerationStage.ROUGH, done, steps, "Rough sketch", lastPreview))
                }
                done == steps -> {
                    lastPreview = runVae(sess, sp, latents)
                    onProgress(GenerationProgress(GenerationStage.DETAILED, done, steps, "Detailed", lastPreview))
                }
                done == steps / 2 || done == (steps * 3) / 4 -> {
                    lastPreview = runVae(sess, sp, latents)
                    val label = when {
                        done < steps * 0.6f -> "Composition"
                        done < steps * 0.85f -> "Stone texture"
                        else -> "Roofs & details"
                    }
                    onProgress(GenerationProgress(GenerationStage.REFINING, done, steps, label, lastPreview))
                }
                else -> {
                    onProgress(GenerationProgress(GenerationStage.REFINING, done, steps, "Refining", lastPreview))
                }
            }
        }
        lastPreview ?: runVae(sess, sp, latents)
    }

    // --- Submodel runs -------------------------------------------------------

    private fun runTextEncoder(prompt: String): FloatArray {
        val sess = sessions ?: throw IllegalStateException("QNN engine not loaded")
        val sp = specs ?: throw IllegalStateException("QNN metadata not loaded")
        val tok = tokenizer ?: throw IllegalStateException("Tokenizer not loaded")
        return runTextEncoderTokens(sess, sp, tok.encode(prompt))
    }

    private fun runTextEncoderTokens(
        sess: Map<String, OrtSession>,
        sp: Map<String, Map<String, TensorSpec>>,
        tokens: IntArray,
    ): FloatArray {
        val session = sess["text_encoder"] ?: throw IllegalStateException("Text encoder session missing")
        val spec = sp["text_encoder"] ?: throw IllegalStateException("Text encoder metadata missing")
        val inSpec = spec.entries.firstOrNull { it.key.startsWith("in:") }?.value
            ?: throw IllegalStateException("Text encoder has no input spec")
        val outSpec = spec.entries.firstOrNull { it.key.startsWith("out:") }?.value
            ?: throw IllegalStateException("Text encoder has no output spec")
        val inputTensor = makeTensor(inSpec, tokens)
        val outputs = session.run(mapOf(inSpec.graphName to inputTensor))
        val result = readTensor(outSpec, outputs[0])
        inputTensor.close()
        outputs.close()
        return result
    }

    private fun runUnetPass(
        sess: Map<String, OrtSession>,
        sp: Map<String, Map<String, TensorSpec>>,
        latent: FloatArray,
        timestep: Int,
        textEmb: FloatArray,
        controlImage: FloatArray,
    ): FloatArray {
        val unetSession = sess["unet"] ?: throw IllegalStateException("UNet session missing")
        val unetSpec = sp["unet"] ?: throw IllegalStateException("UNet metadata missing")
        val controlSpec = sp["controlnet"]
        val controlSession = sess["controlnet"]

        // ControlNet first: residuals for this step.
        val residuals = mutableMapOf<String, FloatArray>()
        if (controlSession != null && controlSpec != null) {
            val cnInputs = mutableMapOf<String, OnnxTensor>()
            for ((key, s) in controlSpec) {
                if (!key.startsWith("in:")) continue
                when (s.name) {
                    "text_emb" -> cnInputs[s.graphName] = makeTensor(s, textEmb)
                    "image_cond" -> cnInputs[s.graphName] = makeTensor(s, controlImage)
                    "latent" -> cnInputs[s.graphName] = makeTensor(s, latent)
                    "timestep" -> cnInputs[s.graphName] = makeTensor(s, floatArrayOf(timestep.toFloat()))
                    else -> Unit
                }
            }
            val cnOutputs = controlSession.run(cnInputs)
            for ((key, s) in controlSpec) {
                if (!key.startsWith("out:")) continue
                // Result.get(String) returns Optional<OnnxValue>, not
                // OnnxValue — unwrap it (get(int) is the direct one).
                val value = cnOutputs[s.graphName].orElse(null) ?: continue
                residuals[s.name] = readTensor(s, value)
            }
            cnInputs.values.forEach { it.close() }
            cnOutputs.close()
        }

        // UNet: latent + timestep + text_emb + ControlNet residuals.
        val unetInputs = mutableMapOf<String, OnnxTensor>()
        for ((key, s) in unetSpec) {
            if (!key.startsWith("in:")) continue
            when (s.name) {
                "latent" -> unetInputs[s.graphName] = makeTensor(s, latent)
                "timestep" -> unetInputs[s.graphName] = makeTensor(s, floatArrayOf(timestep.toFloat()))
                "text_emb" -> unetInputs[s.graphName] = makeTensor(s, textEmb)
                else -> {
                    // ControlNet residual inputs: controlnet_midblock /
                    // controlnet_downblockN. Only fed if the UNet graph
                    // actually declares them (defensive: metadata varies).
                    val mapped = when {
                        s.name == "controlnet_midblock" -> residuals["mid_block"]
                        s.name.startsWith("controlnet_downblock") -> {
                            val n = s.name.removePrefix("controlnet_downblock").toIntOrNull()
                            if (n != null) residuals["down_block_$n"] else null
                        }
                        else -> null
                    }
                    if (mapped != null) {
                        unetInputs[s.graphName] = makeTensor(s, mapped)
                    }
                }
            }
        }
        val unetOutputs = unetSession.run(unetInputs)
        val outSpec = unetSpec.entries.firstOrNull { it.key.startsWith("out:") }?.value
            ?: throw IllegalStateException("UNet has no output spec")
        val result = readTensor(outSpec, unetOutputs[0])
        unetInputs.values.forEach { it.close() }
        unetOutputs.close()
        return result
    }

    private fun runVae(
        sess: Map<String, OrtSession>,
        sp: Map<String, Map<String, TensorSpec>>,
        latents: FloatArray,
    ): Bitmap {
        val vaeSession = sess["vae"] ?: throw IllegalStateException("VAE session missing")
        val vaeSpec = sp["vae"] ?: throw IllegalStateException("VAE metadata missing")
        val inSpec = vaeSpec.entries.firstOrNull { it.key.startsWith("in:") }?.value
            ?: throw IllegalStateException("VAE has no input spec")
        val outSpec = vaeSpec.entries.firstOrNull { it.key.startsWith("out:") }?.value
            ?: throw IllegalStateException("VAE has no output spec")
        val inputTensor = makeTensor(inSpec, latents)
        val outputs = vaeSession.run(mapOf(inSpec.graphName to inputTensor))
        val decoded = readTensor(outSpec, outputs[0])
        inputTensor.close()
        outputs.close()
        // NHWC [1, H, W, 3], values [0, 1] -> ARGB_8888.
        val shape = outSpec.shape
        val height = shape.getOrNull(1)?.toInt()?.takeIf { it > 0 } ?: 512
        val width = shape.getOrNull(2)?.toInt()?.takeIf { it > 0 } ?: 512
        val pixels = IntArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val base = (y * width + x) * 3
                val r = (decoded[base].coerceIn(0f, 1f) * 255f).toInt()
                val g = (decoded[base + 1].coerceIn(0f, 1f) * 255f).toInt()
                val b = (decoded[base + 2].coerceIn(0f, 1f) * 255f).toInt()
                pixels[y * width + x] = Color.argb(0xFF, r, g, b)
            }
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    // --- Tensor helpers (w8a16 uint16 quant, patched wrappers) -------------

    private fun makeTensor(spec: TensorSpec, data: FloatArray): OnnxTensor {
        val env = ortEnv ?: throw IllegalStateException("ORT environment not initialized")
        return if (spec.isU16) {
            val scale = spec.scale ?: 1.0f
            val zp = spec.zeroPoint ?: 0
            val bytes = ByteBuffer.allocateDirect(data.size * 2).order(ByteOrder.nativeOrder())
            val shorts = bytes.asShortBuffer()
            for (i in data.indices) {
                val q = ((data[i] / scale) + zp).toInt().coerceIn(0, 65535)
                shorts.put(i, q.toShort())
            }
            OnnxTensor.createTensor(env, shorts, spec.shape)
        } else {
            // ORT 1.29 has no createTensor(env, FloatArray, shape):
            // the Buffer overloads are the only ones taking a shape,
            // so wrap the array in a FloatBuffer.
            OnnxTensor.createTensor(env, FloatBuffer.wrap(data), spec.shape)
        }
    }

    private fun makeTensor(spec: TensorSpec, data: IntArray): OnnxTensor {
        val env = ortEnv ?: throw IllegalStateException("ORT environment not initialized")
        return OnnxTensor.createTensor(env, IntBuffer.wrap(data), spec.shape)
    }

    private fun readTensor(spec: TensorSpec, value: OnnxValue?): FloatArray {
        requireNotNull(value) { "Missing output tensor for ${spec.name}" }
        val tensor = value as OnnxTensor
        // getValue() returns a multidimensional array, NOT a flat
        // ShortArray/FloatArray — use the flat Buffer getters instead.
        return if (spec.isU16) {
            val buf = tensor.shortBuffer
                ?: throw IllegalStateException("Output ${spec.name} has no short buffer")
            val scale = spec.scale ?: 1.0f
            val zp = spec.zeroPoint ?: 0
            FloatArray(buf.remaining()) { i -> ((buf.get(i).toInt() and 0xFFFF) - zp) * scale }
        } else {
            val buf = tensor.floatBuffer
                ?: throw IllegalStateException("Output ${spec.name} has no float buffer")
            FloatArray(buf.remaining()) { i -> buf.get(i) }
        }
    }

    // --- Sessions / metadata -------------------------------------------------

    private fun createSession(env: OrtEnvironment, file: File): OrtSession {
        // SessionOptions is nested: OrtSession.SessionOptions, not a
        // top-level class (ORT 1.29, ai.onnxruntime package).
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(4)
        opts.setInterOpNumThreads(1)
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        opts.addQnn(
            mapOf(
                "backend_path" to "$nativeLibDir/libQnnHtp.so",
                "htp_performance_mode" to "burst",
            ),
        )
        return env.createSession(file.absolutePath, opts)
    }

    /**
     * Parses a Qualcomm AI Hub `metadata.json` for one model directory.
     * Returns, per submodel file (e.g. `text_encoder`), its input/output
     * specs keyed by `in:<logical-name>` / `out:<logical-name>`, with
     * graph names resolved for the patched wrappers (uint16 graph I/O
     * gets the `_i16` suffix).
     *
     * Real schema (verified on the v0.67.0 bundles): `model_files` is a
     * LIST of `{filename, inputs[], outputs[]}`; each tensor entry has
     * `name`, `shape`, `dtype` (`DTYPE_UINT16` / `DTYPE_INT32` /
     * `DTYPE_FLOAT32`) and `quantization_parameters: {scale,
     * zero_point?}` — zero_point absent means 0 (symmetric quant).
     * The submodel name is the .onnx file's stem (`text_encoder`,
     * `unet`, `vae`, `controlnet`).
     */
    private fun parseMetadataFile(metadataFile: File): Map<String, Map<String, TensorSpec>> {
        if (!metadataFile.exists()) {
            throw IllegalStateException("metadata.json missing: $metadataFile")
        }
        val root = JSONObject(metadataFile.readText(Charsets.UTF_8))
        val files = root.optJSONArray("model_files")
            ?: throw IllegalStateException("metadata.json has no model_files list: $metadataFile")
        val result = mutableMapOf<String, Map<String, TensorSpec>>()
        for (i in 0 until files.length()) {
            val entry = files.getJSONObject(i)
            val filename = entry.optString("filename", "")
            if (filename.isBlank()) continue
            val submodelName = File(filename).nameWithoutExtension
            val specMap = mutableMapOf<String, TensorSpec>()
            for ((section, prefix) in listOf("inputs" to "in", "outputs" to "out")) {
                val tensors = entry.optJSONArray(section) ?: continue
                for (j in 0 until tensors.length()) {
                    val specJson = tensors.getJSONObject(j)
                    val name = specJson.optString("name", "")
                    if (name.isBlank()) continue
                    val dtype = when (specJson.optString("dtype", "DTYPE_FLOAT32")) {
                        "DTYPE_UINT16" -> "uint16"
                        "DTYPE_INT32" -> "int32"
                        "DTYPE_FLOAT32" -> "float32"
                        else -> "float32"
                    }
                    val shapeJson = specJson.optJSONArray("shape")
                    val shape = LongArray(shapeJson?.length() ?: 0) { k -> shapeJson!!.getLong(k) }
                    val qp = specJson.optJSONObject("quantization_parameters")
                    val scale = qp?.let {
                        if (it.has("scale")) it.optDouble("scale").toFloat() else null
                    }
                    val zeroPoint = qp?.let {
                        if (it.has("zero_point")) it.optInt("zero_point") else null
                    }
                    val graphName = if (dtype == "uint16") "${name}_i16" else name
                    specMap["$prefix:$name"] = TensorSpec(
                        name = name,
                        graphName = graphName,
                        shape = shape,
                        dtype = dtype,
                        scale = scale,
                        zeroPoint = zeroPoint,
                    )
                }
            }
            result[submodelName] = specMap
        }
        return result
    }

    private fun configureNativeEnvironment(context: Context) {
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        val current = System.getenv("LD_LIBRARY_PATH").orEmpty()
        if (current.contains(nativeLibDir)) return
        val newPath = if (current.isBlank()) nativeLibDir else "$nativeLibDir:$current"
        try {
            Os.setenv("LD_LIBRARY_PATH", newPath, true)
        } catch (e: Exception) {
            Log.w(TAG, "Could not set LD_LIBRARY_PATH: ${e.message}")
        }
    }

    companion object {
        private const val TAG = "QnnDiffusion"
        private const val DEFAULT_SEED = 42L
        private const val CFG_SCALE = 7.5f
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
