package com.chao.scenbox.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.util.Half
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Turns the colour painting into the AI's starting point (img2img), so
 * painted colours actually reach the picture: a green area starts green,
 * a blue strip starts as blue. Without it the AI only ever saw the lines
 * and a sentence (Chao, 2026-12-11: "if colours don't mean anything...").
 *
 * Model: sdxs_512/encoder/ from training/sdxs_encoder_export.py — the
 * SDXS tiny VAE's encoder (TAESD). image NHWC [1,512,512,3] 0..1 ->
 * latent NCHW [1,4,64,64], already in SD 1.5's scaled latent space.
 * Optional: when it's missing, painting works as before (lines + words).
 */
class ColourEncoder(private val context: Context) {
    private var session: OrtSession? = null
    private var env: OrtEnvironment? = null
    var loadError: String? = null
        private set

    val isReady: Boolean get() = session != null

    /** Loads if the model is there; never throws. */
    fun load(): Boolean {
        if (session != null) return true
        val file = SdxsEngine.findOnnx(File(ModelManager.sdxsDir(context), "encoder")) ?: run {
            loadError = "colour encoder not installed (sdxs_512/encoder)"
            return false
        }
        return try {
            QnnRuntime.configureNativeEnvironment(context)
            val e = OrtEnvironment.getEnvironment()
            QnnRuntime.ensureRegistered(e)
            session = QnnRuntime.createSession(context, e, file)
            env = e
            loadError = null
            Log.i(TAG, "Colour encoder loaded: ${file.path}")
            true
        } catch (ex: Exception) {
            Log.e(TAG, "Colour encoder failed to load", ex)
            loadError = "colour encoder failed: ${ex.message ?: ex.javaClass.simpleName}"
            false
        }
    }

    /** [bitmap] (any size, scaled to 512) -> latent, NCHW [4*64*64]. */
    fun encode(bitmap: Bitmap): FloatArray {
        val s = session ?: throw IllegalStateException("Colour encoder not loaded")
        val e = env!!
        val src = if (bitmap.width == 512 && bitmap.height == 512) bitmap else Bitmap.createScaledBitmap(bitmap, 512, 512, true)
        val px = IntArray(512 * 512)
        src.getPixels(px, 0, 512, 0, 0, 512, 512)
        val data = FloatArray(512 * 512 * 3)
        for (i in px.indices) {
            val c = px[i]
            data[i * 3] = ((c shr 16) and 0xFF) / 255f
            data[i * 3 + 1] = ((c shr 8) and 0xFF) / 255f
            data[i * 3 + 2] = (c and 0xFF) / 255f
        }
        val name = s.inputNames.first()
        val shape = longArrayOf(1, 512, 512, 3)
        val type = (s.inputInfo[name]?.info as? TensorInfo)?.type
        val t = if (type == OnnxJavaType.FLOAT16) {
            val buf = ByteBuffer.allocateDirect(data.size * 2).order(ByteOrder.nativeOrder())
            val sb = buf.asShortBuffer()
            for (i in data.indices) sb.put(i, Half.toHalf(data[i]))
            OnnxTensor.createTensor(e, buf, shape, OnnxJavaType.FLOAT16)
        } else {
            OnnxTensor.createTensor(e, FloatBuffer.wrap(data), shape)
        }
        return try {
            s.run(mapOf(name to t)).use { res ->
                val o = res[0] as OnnxTensor
                if (o.info.type == OnnxJavaType.FLOAT16) {
                    val sb = o.byteBuffer.order(ByteOrder.nativeOrder()).asShortBuffer()
                    FloatArray(sb.remaining()) { Half.toFloat(sb.get(it)) }
                } else {
                    val b = o.floatBuffer
                    FloatArray(b.remaining()) { b.get(it) }
                }
            }
        } finally {
            t.close()
        }
    }

    fun release() {
        runCatching { session?.close() }
        session = null
    }

    companion object {
        private const val TAG = "ColourEncoder"

        /** NCHW [1,4,64,64] -> NHWC [1,64,64,4] (the Qualcomm SD 1.5 UNet's layout). */
        fun toNhwc(nchw: FloatArray, c: Int = 4, h: Int = 64, w: Int = 64): FloatArray {
            val out = FloatArray(nchw.size)
            for (ch in 0 until c) for (y in 0 until h) for (x in 0 until w) {
                out[(y * w + x) * c + ch] = nchw[(ch * h + y) * w + x]
            }
            return out
        }
    }
}
