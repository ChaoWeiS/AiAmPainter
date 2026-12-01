package com.chao.scenbox.sketch

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import com.chao.scenbox.ai.CannyEdgeDetector
import com.chao.scenbox.ai.ControlNetConditioning
import com.chao.scenbox.ai.GenerationRequest

/**
 * Sketch -> what the AI gets.
 *
 * 1. HINT (shape): the painting is "squinted" (shrunk to a thumbnail
 *    and blown back up, like an artist judging the general feel), then
 *    the boundaries between its colour masses become the ControlNet
 *    edge map. Thin pen strokes are added as crisp detail lines. So the
 *    AI follows the broad composition, not every brush wobble.
 *
 * 2. PROMPT (meaning): each named colour plus WHERE it sits on the
 *    canvas, e.g. "white pillars in the center, water at the bottom".
 *
 * (Once the VAE encoder is compiled for the NPU, the painting's actual
 * colours will also seed the image — img2img — so the palette carries
 * over, not only the shapes.)
 *
 * Honest limit: Stable Diffusion has one prompt for the whole picture —
 * it does not truly bind "pillars" to those exact strokes. The edges pin
 * the shapes and the position words steer it, which works for clear
 * layouts like pillars-over-stairs; with many small labelled things it
 * can mix them up. True per-region prompts (regional attention) would
 * need changes inside the UNet, which the precompiled NPU bundles don't
 * allow.
 */
object SketchConditioning {

    const val SIZE = 512

    val NEGATIVE_PROMPT = "line art, pencil sketch, hatching, ink drawing, monochrome, flat, " +
        "blurry, lowres, text, watermark, deformed, ugly"

    /** Canvas "paper" colour — what unpainted areas are. */
    const val PAPER: Int = 0xFFF2F0EA.toInt()

    /** Strokes thinner than this (canvas fraction) are pen detail lines. */
    private const val PEN_MAX_WIDTH = 0.012f

    /** How small the AI "squints" at the painting (px) before reading shapes. */
    private const val SQUINT_PX = 64

    /** The colour painting itself, [size] x [size]. */
    fun renderPainting(sketch: Sketch, size: Int = SIZE): Bitmap {
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(PAPER)
        val paint = Paint().apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            isAntiAlias = true
        }
        for (stroke in sketch.strokes) {
            paint.color = stroke.color
            val px = (stroke.width * size).coerceAtLeast(1f)
            paint.strokeWidth = px
            val pts = stroke.points
            if (pts.size == 1) {
                paint.style = Paint.Style.FILL
                canvas.drawCircle(pts[0].x * size, pts[0].y * size, px / 2f, paint)
                paint.style = Paint.Style.STROKE
                continue
            }
            val path = Path()
            path.moveTo(pts[0].x * size, pts[0].y * size)
            for (i in 1 until pts.size) path.lineTo(pts[i].x * size, pts[i].y * size)
            canvas.drawPath(path, paint)
        }
        return bitmap
    }

    /**
     * The artist's squint: shrink the painting to a thumbnail and blow it
     * back up. Small wobbles and brush texture disappear; the big masses
     * and where they meet remain — the "general feel" the AI should read.
     */
    fun renderSquint(sketch: Sketch): Bitmap {
        val small = Bitmap.createScaledBitmap(renderPainting(sketch, SIZE), SQUINT_PX, SQUINT_PX, true)
        return Bitmap.createScaledBitmap(small, SIZE, SIZE, true)
    }

    /**
     * The ControlNet hint (white edges on black, 512 px):
     *  - boundaries between COLOUR MASSES of the squinted painting, found
     *    per colour channel (red / green / blue separately), so two
     *    colours of similar brightness still get an edge between them;
     *  - plus thin pen strokes drawn as-is (deliberate detail lines).
     */
    fun renderHint(sketch: Sketch): Bitmap {
        val squint = renderSquint(sketch)
        val n = SIZE * SIZE
        val px = IntArray(n)
        squint.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val edges = BooleanArray(n)
        for (shift in intArrayOf(16, 8, 0)) {
            val channel = IntArray(n) { i ->
                val v = (px[i] shr shift) and 0xFF
                (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            }
            val chBmp = Bitmap.createBitmap(channel, SIZE, SIZE, Bitmap.Config.ARGB_8888)
            val e = CannyEdgeDetector.detectEdges(chBmp, SIZE, 12f, 32f)
            val ep = IntArray(n)
            e.getPixels(ep, 0, SIZE, 0, 0, SIZE, SIZE)
            for (i in 0 until n) if ((ep[i] and 0xFF) > 127) edges[i] = true
        }
        val out = IntArray(n) { if (edges[it]) Color.WHITE else Color.BLACK }
        val bitmap = Bitmap.createBitmap(out, SIZE, SIZE, Bitmap.Config.ARGB_8888)
        // Pen-thin strokes are intentional detail: keep them crisp.
        val canvas = Canvas(bitmap)
        val paint = Paint().apply {
            color = Color.WHITE
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            strokeWidth = 2f
            isAntiAlias = true
        }
        for (stroke in sketch.strokes) {
            if (stroke.width > PEN_MAX_WIDTH || stroke.points.size < 2) continue
            val path = Path()
            val pts = stroke.points
            path.moveTo(pts[0].x * SIZE, pts[0].y * SIZE)
            for (i in 1 until pts.size) path.lineTo(pts[i].x * SIZE, pts[i].y * SIZE)
            canvas.drawPath(path, paint)
        }
        return bitmap
    }

    /** "white pillars in the center, stone stairs at the bottom, <style>". */
    fun buildPrompt(sketch: Sketch): String {
        val styleText = sketch.style.prompt
        var used = ControlNetConditioning.estimateClipTokens(styleText) + 1
        val parts = ArrayList<String>()
        // Biggest things first: if the 77-token budget runs out, the
        // small details are the ones dropped, not the main subject.
        val ordered = sketch.labels.sortedByDescending { label ->
            sketch.bounds(label.strokeIds)?.let { (it[2] - it[0]) * (it[3] - it[1]) } ?: 0f
        }
        for (label in ordered) {
            val b = sketch.bounds(label.strokeIds) ?: continue
            val phrase = "${label.text} ${positionPhrase(b)}"
            val cost = ControlNetConditioning.estimateClipTokens(phrase) + 1
            if (used + cost > PROMPT_TOKEN_BUDGET) continue
            parts.add(phrase)
            used += cost
        }
        // Style FIRST: CLIP attends most to the start of the prompt, and
        // with the style last the first Pad test ignored it.
        return (listOf(styleText) + parts).joinToString(", ")
    }

    fun buildRequest(sketch: Sketch): GenerationRequest = GenerationRequest(
        cannyHint = renderHint(sketch),
        prompt = buildPrompt(sketch),
        negativePrompt = NEGATIVE_PROMPT,
        controlStrength = sketch.follow.strength,
        controlEnd = sketch.follow.end,
    )

    /** Where a bounding box sits, in thirds: "at the top left", "in the center"… */
    internal fun positionPhrase(b: FloatArray): String {
        val cx = (b[0] + b[2]) / 2f
        val cy = (b[1] + b[3]) / 2f
        val wide = b[2] - b[0] > 0.7f
        val tall = b[3] - b[1] > 0.7f
        val h = when {
            wide -> ""
            cx < 1f / 3f -> "left"
            cx > 2f / 3f -> "right"
            else -> ""
        }
        val v = when {
            tall -> ""
            cy < 1f / 3f -> "top"
            cy > 2f / 3f -> "bottom"
            else -> ""
        }
        // A line spanning the canvas (horizon, sea, ground) is "across",
        // not "in the center" — that misled the model in the first test.
        if (wide && !tall) {
            return when (v) {
                "top" -> "across the top"
                "bottom" -> "across the bottom"
                else -> "across the middle"
            }
        }
        if (tall && !wide) {
            return when (h) {
                "left" -> "along the left side"
                "right" -> "along the right side"
                else -> "down the middle"
            }
        }
        return when {
            h.isEmpty() && v.isEmpty() -> if (wide && tall) "filling the scene" else "in the center"
            v.isEmpty() -> "on the $h"
            h.isEmpty() -> "at the $v"
            else -> "at the $v $h"
        }
    }

    private const val PROMPT_TOKEN_BUDGET = 70
}
