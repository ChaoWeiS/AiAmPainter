package com.chao.scenbox.sketch

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import com.chao.scenbox.ai.ControlNetConditioning
import com.chao.scenbox.ai.GenerationRequest

/**
 * Sketch -> what the AI gets.
 *
 * 1. HINT (shape): the strokes themselves, drawn as thin white lines on
 *    black at 512x512. That is already what the Canny ControlNet expects
 *    (an edge map), so no Canny pass is run — running Canny on a line
 *    drawing would turn every stroke into a double edge.
 *
 * 2. PROMPT (meaning): each label plus WHERE it is on the canvas, e.g.
 *    "white pillars in the center, stone stairs at the bottom". The
 *    position words help the model put each thing on the right strokes.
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

    fun renderHint(sketch: Sketch): Bitmap {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.BLACK)
        val paint = Paint().apply {
            color = Color.WHITE
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            isAntiAlias = true
        }
        for (stroke in sketch.strokes) {
            // Brush size shows in the hint too, but kept edge-like: a big
            // brush is a bolder line, not a filled blob.
            val px = (stroke.width * SIZE * 0.6f).coerceIn(1.5f, 8f)
            paint.strokeWidth = px
            val pts = stroke.points
            if (pts.size == 1) {
                // A tap: a dot still marks something.
                paint.style = Paint.Style.FILL
                canvas.drawCircle(pts[0].x * SIZE, pts[0].y * SIZE, px, paint)
                paint.style = Paint.Style.STROKE
                continue
            }
            val path = Path()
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
