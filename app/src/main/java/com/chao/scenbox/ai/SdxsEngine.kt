package com.chao.scenbox.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Half
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.util.Random

/**
 * One-step live preview on the NPU: SDXS-512 (Xiaomi's distilled SD,
 * DreamShaper flavour) + its sketch ControlNet + tiny VAE.
 *
 * Measured on a Snapdragon 8 Elite in Qualcomm's cloud (2026-12-10,
 * fp16): UNet 35 ms + ControlNet 16 ms + VAE 9 ms ≈ 61 ms per 512px
 * frame (~16 fps). The look tests on the Legend (training/sdxs_looktest*)
 * settled how the layout must be drawn for it: black lines on white,
 * crisp for hard objects, lightly blurred silhouettes for soft ones.
 *
 * Models come from training/sdxs_export.py, imported to
 * models/sdxs_512/:
 *   text_encoder/…onnx + .bin   tokens int32 [1,77] -> [1,77,768]
 *   painter/…onnx + .bin        noise [1,4,64,64], text_emb [1,77,768],
 *                               control NHWC [1,512,512,3] 0..1,
 *                               control_scale [1] -> image NHWC 0..1
 *   vocab.json, merges.txt      CLIP tokenizer (same family as SD 1.5)
 * The painter is ControlNet + UNet + VAE fused into ONE graph, so a
 * frame is one NPU call. Its graph I/O may be float32 or float16
 * depending on how AI Hub compiled it; the type is read from the session.
 *
 * Not thread-safe: call [paint] from one coroutine at a time.
 */
class SdxsEngine(private val context: Context) {

    var isReady by mutableStateOf(false)
        private set
    var statusMessage by mutableStateOf("Live preview not loaded")
        private set
    /** Last frame's NPU time, for the fps readout. */
    var lastFrameMs by mutableStateOf(0L)
        private set

    private var env: OrtEnvironment? = null
    private var textSession: OrtSession? = null
    private var painterSession: OrtSession? = null
    private var tokenizer: ClipTokenizer? = null

    private var cachedPrompt: String? = null
    private var cachedEmb: FloatArray? = null
    private var cachedSeed: Long? = null
    private var cachedNoise: FloatArray? = null
    private var pixels: IntArray? = null

    suspend fun load() = withContext(Dispatchers.IO) {
        if (isReady) return@withContext
        val dir = ModelManager.sdxsDir(context)
        try {
            val te = findOnnx(File(dir, "text_encoder"))
            val pa = findOnnx(File(dir, "painter"))
            if (te == null || pa == null) {
                statusMessage = "Live preview models not installed (sdxs_512)."
                return@withContext
            }
            QnnRuntime.configureNativeEnvironment(context)
            val e = OrtEnvironment.getEnvironment()
            env = e
            QnnRuntime.ensureRegistered(e)
            statusMessage = "Loading live preview…"
            val t0 = SystemClock.elapsedRealtime()
            textSession = QnnRuntime.createSession(context, e, te)
            painterSession = QnnRuntime.createSession(context, e, pa)
            Log.i(TAG, "SDXS sessions in ${SystemClock.elapsedRealtime() - t0} ms; painter inputs=" +
                painterSession!!.inputNames.joinToString())
            val bundled = BundledTokenizer.files(context)
            val vocab = listOf(File(dir, "vocab.json"), File(ModelManager.modelsDir(context), "vocab.json"), bundled.first)
                .firstOrNull { it.exists() }
            val merges = listOf(File(dir, "merges.txt"), File(ModelManager.modelsDir(context), "merges.txt"), bundled.second)
                .firstOrNull { it.exists() }
            tokenizer = ClipTokenizer(vocab, merges)
            isReady = true
            statusMessage = "Live preview ready"
        } catch (ex: Exception) {
            Log.e(TAG, "SDXS load failed", ex)
            release()
            statusMessage = "Live preview failed to load: ${ex.message ?: ex.javaClass.simpleName}"
        }
    }

    /**
     * One frame. [control] is the 512x512 layout render (black lines on
     * white). The same [seed] gives the same noise every frame, which is
     * what keeps the preview steady while you drag.
     */
    fun paint(prompt: String, control: Bitmap, controlScale: Float = 1f, seed: Long = 7L): Bitmap {
        val e = env ?: throw IllegalStateException("Live preview not loaded")
        val painter = painterSession ?: throw IllegalStateException("Live preview not loaded")
        val t0 = SystemClock.elapsedRealtime()

        val emb = if (prompt == cachedPrompt && cachedEmb != null) cachedEmb!! else {
            encode(prompt).also { cachedPrompt = prompt; cachedEmb = it }
        }
        val noise = if (seed == cachedSeed && cachedNoise != null) cachedNoise!! else {
            val r = Random(seed)
            FloatArray(4 * 64 * 64) { r.nextGaussian().toFloat() }.also { cachedSeed = seed; cachedNoise = it }
        }
        val ctrl = bitmapToNhwc(control)

        val names = painter.inputNames.toList()
        fun nameFor(key: String, index: Int) = names.firstOrNull { it.contains(key, true) } ?: names[index]
        val inputs = linkedMapOf(
            nameFor("noise", 0) to tensor(e, painter, nameFor("noise", 0), noise, longArrayOf(1, 4, 64, 64)),
            nameFor("text", 1) to tensor(e, painter, nameFor("text", 1), emb, longArrayOf(1, 77, 768)),
            nameFor("scale", 3) to tensor(e, painter, nameFor("scale", 3), floatArrayOf(controlScale), longArrayOf(1)),
        )
        // "control" is a substring of "control_scale": pick the one that isn't the scale.
        val controlName = names.firstOrNull { it.contains("control", true) && !it.contains("scale", true) } ?: names[2]
        inputs[controlName] = tensor(e, painter, controlName, ctrl, longArrayOf(1, 512, 512, 3))
        val out = try {
            painter.run(inputs).use { res -> readFloats(res[0] as OnnxTensor) }
        } finally {
            inputs.values.forEach { it.close() }
        }
        val bmp = nhwcToBitmap(out, 512, 512)
        lastFrameMs = SystemClock.elapsedRealtime() - t0
        return bmp
    }

    private fun encode(prompt: String): FloatArray {
        val e = env!!
        val s = textSession ?: throw IllegalStateException("Live preview not loaded")
        val tokens = tokenizer!!.encode(prompt)
        val name = s.inputNames.first()
        val t = OnnxTensor.createTensor(e, IntBuffer.wrap(tokens), longArrayOf(1, 77))
        return try {
            s.run(mapOf(name to t)).use { res -> readFloats(res[0] as OnnxTensor) }
        } finally {
            t.close()
        }
    }

    /** float32 or float16, whichever the compiled graph declares for this input. */
    private fun tensor(e: OrtEnvironment, s: OrtSession, name: String, data: FloatArray, shape: LongArray): OnnxTensor {
        val type = (s.inputInfo[name]?.info as? TensorInfo)?.type
        return if (type == OnnxJavaType.FLOAT16) {
            val buf = ByteBuffer.allocateDirect(data.size * 2).order(ByteOrder.nativeOrder())
            val sb = buf.asShortBuffer()
            for (i in data.indices) sb.put(i, Half.toHalf(data[i]))
            OnnxTensor.createTensor(e, buf, shape, OnnxJavaType.FLOAT16)
        } else {
            OnnxTensor.createTensor(e, FloatBuffer.wrap(data), shape)
        }
    }

    /** The compiled graphs output fp16 (checked 2026-12-10): convert ourselves, don't rely on ORT upcasting. */
    private fun readFloats(t: OnnxTensor): FloatArray {
        return if (t.info.type == OnnxJavaType.FLOAT16) {
            val sb = t.byteBuffer.order(ByteOrder.nativeOrder()).asShortBuffer()
            FloatArray(sb.remaining()) { Half.toFloat(sb.get(it)) }
        } else {
            val b = t.floatBuffer
            FloatArray(b.remaining()) { b.get(it) }
        }
    }

    private fun bitmapToNhwc(b: Bitmap): FloatArray {
        val src = if (b.width == 512 && b.height == 512) b else Bitmap.createScaledBitmap(b, 512, 512, true)
        val px = IntArray(512 * 512)
        src.getPixels(px, 0, 512, 0, 0, 512, 512)
        val out = FloatArray(512 * 512 * 3)
        for (i in px.indices) {
            val c = px[i]
            out[i * 3] = ((c shr 16) and 0xFF) / 255f
            out[i * 3 + 1] = ((c shr 8) and 0xFF) / 255f
            out[i * 3 + 2] = (c and 0xFF) / 255f
        }
        return out
    }

    private fun nhwcToBitmap(d: FloatArray, w: Int, h: Int): Bitmap {
        val px = pixels?.takeIf { it.size == w * h } ?: IntArray(w * h).also { pixels = it }
        for (i in 0 until w * h) {
            val r = (d[i * 3].coerceIn(0f, 1f) * 255f).toInt()
            val g = (d[i * 3 + 1].coerceIn(0f, 1f) * 255f).toInt()
            val b = (d[i * 3 + 2].coerceIn(0f, 1f) * 255f).toInt()
            px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    fun release() {
        runCatching { textSession?.close() }
        runCatching { painterSession?.close() }
        textSession = null; painterSession = null
        cachedPrompt = null; cachedEmb = null
        isReady = false
    }

    companion object {
        private const val TAG = "SdxsEngine"

        /** The .onnx wrapper in a compiled-model folder (AI Hub names vary). */
        fun findOnnx(dir: File): File? =
            dir.walkTopDown().filter { it.isFile && it.extension == "onnx" }
                .sortedBy { it.path.length }.firstOrNull()
    }
}
