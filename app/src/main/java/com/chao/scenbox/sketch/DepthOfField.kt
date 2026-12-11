package com.chao.scenbox.sketch

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Depth of field from the layers (2026-12-11), applied to the finished
 * AI painting — no extra AI run, a quick blur on the phone.
 *
 * Each layer gets a stand-in distance from its place in the stack: the
 * front layer is 1, each step back doubles it, bare paper (sky / whatever
 * is behind every layer) is furthest. Blur follows a real lens's circle
 * of confusion, |focus/d − 1|: things far behind the focus blur a bit,
 * things in front of it blur a lot — the out-of-focus flowers in front of
 * a sharp cave opening.
 *
 * Front layers are composited last with soft edges, so their blur spills
 * over what's behind them, as foreground bokeh does.
 */
object DepthOfField {

    /** Blur radius (px at 512) at full strength for one "unit" of defocus. */
    private const val MAX_RADIUS = 14f

    fun apply(image: Bitmap, sketch: Sketch): Bitmap {
        val focusId = sketch.focusLayerId ?: return image
        if (sketch.blur <= 0f || sketch.layers.size < 2) return image
        val n = sketch.layers.size
        val focusRank = sketch.depthRank(focusId).takeIf { it >= 0 } ?: return image
        val w = image.width
        val h = image.height
        if (w != h) return image
        val map = SketchConditioning.renderLayerMap(sketch, w)

        // value in map: 0 = paper (behind everything), rank+1 otherwise.
        fun distance(mapValue: Int): Float = 2f.pow(n - mapValue) // front (n) -> 1, paper (0) -> 2^n
        val dFocus = distance(focusRank + 1)
        fun radius(mapValue: Int): Int {
            val coc = min(abs(dFocus / distance(mapValue) - 1f), 4f)
            return (sketch.blur * MAX_RADIUS * coc * w / 512f).roundToInt()
        }

        val src = IntArray(w * h).also { image.getPixels(it, 0, w, 0, 0, w, h) }
        val r = FloatArray(w * h) { ((src[it] shr 16) and 0xFF).toFloat() }
        val g = FloatArray(w * h) { ((src[it] shr 8) and 0xFF).toFloat() }
        val b = FloatArray(w * h) { (src[it] and 0xFF).toFloat() }
        val outR = r.copyOf(); val outG = g.copyOf(); val outB = b.copyOf()

        // Back to front: paper first, the front layer last.
        for (value in 0..n) {
            val rad = radius(value)
            if (rad < 1) continue
            var any = false
            val mask = FloatArray(w * h) { if (map[it] == value) { any = true; 1f } else 0f }
            if (!any) continue
            val br = blur(r, w, h, rad); val bg = blur(g, w, h, rad); val bb = blur(b, w, h, rad)
            // Soft edge: nearer-than-focus layers spread out (bokeh spills), others stay inside.
            val feather = if (value - 1 > focusRank) max(2, rad) else max(1, rad / 3)
            val a = blur(mask, w, h, feather)
            for (i in a.indices) {
                val t = if (value - 1 > focusRank) min(1f, a[i] * 1.5f) else a[i]
                if (t <= 0f) continue
                outR[i] += (br[i] - outR[i]) * t
                outG[i] += (bg[i] - outG[i]) * t
                outB[i] += (bb[i] - outB[i]) * t
            }
        }
        val out = IntArray(w * h) { i ->
            (0xFF shl 24) or (outR[i].toInt().coerceIn(0, 255) shl 16) or
                (outG[i].toInt().coerceIn(0, 255) shl 8) or outB[i].toInt().coerceIn(0, 255)
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    /** Three box passes each way ≈ Gaussian. */
    private fun blur(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        val r = max(1, radius / 2)
        var a = src
        repeat(3) { a = box(a, w, h, r, true); a = box(a, w, h, r, false) }
        return a
    }

    private fun box(a: FloatArray, w: Int, h: Int, r: Int, horizontal: Boolean): FloatArray {
        val o = FloatArray(a.size)
        val len = if (horizontal) w else h
        val lines = if (horizontal) h else w
        val win = 2 * r + 1
        for (line in 0 until lines) {
            fun at(i: Int): Float {
                val c = i.coerceIn(0, len - 1)
                return if (horizontal) a[line * w + c] else a[c * w + line]
            }
            var sum = 0f
            for (i in -r..r) sum += at(i)
            for (i in 0 until len) {
                o[if (horizontal) line * w + i else i * w + line] = sum / win
                sum += at(i + r + 1) - at(i - r)
            }
        }
        return o
    }
}
