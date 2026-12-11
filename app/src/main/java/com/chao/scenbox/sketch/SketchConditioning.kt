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
    private const val PEN_MAX_WIDTH = 0.015f

    /**
     * How small the AI "squints" at the painting (px) before reading shapes.
     * Was 64: fine for big colour blocks, but outline-style drawings broke
     * into dotted speckle that ControlNet read as dense grey texture (Pad,
     * 2026-12-11). 192 keeps lines continuous and still drops brush wobble.
     */
    private const val SQUINT_PX = 192

    /** Edge thresholds on the squinted painting; low ones picked up speckle (was 12 / 32). */
    private const val EDGE_LOW = 30f
    private const val EDGE_HIGH = 80f

    /** The colour painting itself, [size] x [size]. */
    fun renderPainting(sketch: Sketch, size: Int = SIZE): Bitmap =
        renderStrokes(sketch.visibleStrokes(), size, PAPER)

    /** One layer on its own, on paper — the layer panel thumbnail. */
    fun renderLayerThumb(sketch: Sketch, layerId: Long, size: Int = 64): Bitmap {
        val layer = sketch.layers.firstOrNull { it.id == layerId } ?: return Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val strokes = sketch.strokes.filter { it.layerId == layerId }
            .map { it.copy(points = it.points.map(layer::toWorld), width = it.width * layer.scale) }
        return renderStrokes(strokes, size, PAPER)
    }

    /**
     * Which layer each pixel shows, back-to-front like the painting:
     * value = depth rank + 1 (0 = bare paper, i.e. "behind everything").
     * Used for depth of field.
     */
    fun renderLayerMap(sketch: Sketch, size: Int = SIZE): IntArray {
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.BLACK)
        val paint = Paint().apply {
            style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND
            isAntiAlias = false
        }
        for (stroke in sketch.visibleStrokes()) {
            // Mostly see-through paint doesn't hide what's behind it.
            if (((stroke.color ushr 24) and 0xFF) < 128) continue
            paint.color = (0xFF shl 24) or (sketch.depthRank(stroke.layerId) + 1)
            drawStroke(canvas, paint, stroke, size)
        }
        val px = IntArray(size * size)
        bitmap.getPixels(px, 0, size, 0, 0, size, size)
        bitmap.recycle()
        for (i in px.indices) px[i] = px[i] and 0xFFFFFF
        return px
    }

    private fun drawStroke(canvas: Canvas, paint: Paint, stroke: Stroke, size: Int) {
        val px = (stroke.width * size).coerceAtLeast(1f)
        paint.strokeWidth = px
        val pts = stroke.points
        if (pts.size == 1) {
            paint.style = Paint.Style.FILL
            canvas.drawCircle(pts[0].x * size, pts[0].y * size, px / 2f, paint)
            paint.style = Paint.Style.STROKE
            return
        }
        val path = Path()
        path.moveTo(pts[0].x * size, pts[0].y * size)
        for (i in 1 until pts.size) path.lineTo(pts[i].x * size, pts[i].y * size)
        canvas.drawPath(path, paint)
    }

    private fun renderStrokes(strokes: List<Stroke>, size: Int, background: Int): Bitmap {
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(background)
        val paint = Paint().apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            isAntiAlias = true
        }
        for (stroke in strokes) {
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
        // Edges come from the colour MASSES only; thin pen lines are added
        // once, below, as single clean lines. (Through the edge finder a
        // thin line became two or three parallel edges — the "rope" look.)
        val masses = renderStrokes(
            sketch.visibleStrokes().filter { it.width > PEN_MAX_WIDTH || it.points.size < 2 }, SIZE, PAPER,
        )
        val squint = Bitmap.createScaledBitmap(
            Bitmap.createScaledBitmap(masses, SQUINT_PX, SQUINT_PX, true), SIZE, SIZE, true,
        )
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
            val e = CannyEdgeDetector.detectEdges(chBmp, SIZE, EDGE_LOW, EDGE_HIGH)
            val ep = IntArray(n)
            e.getPixels(ep, 0, SIZE, 0, 0, SIZE, SIZE)
            for (i in 0 until n) if ((ep[i] and 0xFF) > 127) edges[i] = true
        }
        val out = IntArray(n) { if (edges[it]) Color.WHITE else Color.BLACK }
        // Mutable: pen lines are drawn on it below (a bitmap made from an
        // IntArray is immutable — "Immutable bitmap passed to Canvas", Pad 2026-12-11).
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(out, 0, SIZE, 0, 0, SIZE, SIZE)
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
        for (stroke in sketch.visibleStrokes()) {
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
        val layered = sketch.layers.size > 1
        for (label in ordered) {
            val b = sketch.bounds(label.strokeIds) ?: continue
            val depth = if (layered) sketch.dominantLayer(label.strokeIds)?.let { depthPhrase(sketch, it.id) } else null
            val word = colourWord(label.color, label.text)
            val phrase = (word?.let { "$it " } ?: "") + "${label.text} ${positionPhrase(b)}" + (depth?.let { " $it" } ?: "")
            val cost = ControlNetConditioning.estimateClipTokens(phrase) + 1
            if (used + cost > PROMPT_TOKEN_BUDGET) continue
            parts.add(phrase)
            used += cost
        }
        // Named layers ("cave", "valley") say what's near and what's far.
        if (layered) {
            for (layer in sketch.layers.reversed()) {
                if (!layer.visible || !layer.hasRealName || sketch.strokes.none { it.layerId == layer.id }) continue
                val phrase = "${layer.name} ${depthPhrase(sketch, layer.id)}"
                val cost = ControlNetConditioning.estimateClipTokens(phrase) + 1
                if (used + cost > PROMPT_TOKEN_BUDGET) continue
                parts.add(phrase)
                used += cost
            }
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
        colourImage = if (sketch.colourKeep > 0f) renderColourStart(sketch) else null,
        colourKeep = sketch.colourKeep,
    )

    /** Unpainted areas in the img2img start: neutral grey, so bare paper doesn't push the picture pale. */
    private const val COLOUR_GROUND: Int = 0xFF808080.toInt()

    /**
     * What the AI starts from in img2img: the painting on neutral grey,
     * softened (32 px squint) so it reads as colour areas, not brushwork.
     */
    fun renderColourStart(sketch: Sketch): Bitmap {
        val flat = renderStrokes(sketch.visibleStrokes(), SIZE, COLOUR_GROUND)
        val small = Bitmap.createScaledBitmap(flat, 48, 48, true)
        return Bitmap.createScaledBitmap(small, SIZE, SIZE, true)
    }

    /**
     * A plain word for a paint colour ("green", "dark blue"), so the
     * sentence says "green grass" — or null if the name already has one,
     * or the colour is the default ink.
     */
    internal fun colourWord(argb: Int, name: String): String? {
        if ((argb or 0xFF000000.toInt()) == INK) return null
        val lower = name.lowercase()
        if (COLOUR_WORDS.any { Regex("\\b$it\\b").containsMatchIn(lower) }) return null
        val hsv = FloatArray(3)
        android.graphics.Color.colorToHSV(argb, hsv)
        val (h, s, v) = Triple(hsv[0], hsv[1], hsv[2])
        val base = when {
            v < 0.2f -> return "black"
            s < 0.15f -> return if (v > 0.85f) "white" else "grey"
            (h < 45f || h >= 345f) && v < 0.6f && s > 0.3f -> "brown"
            h < 15f || h >= 345f -> "red"
            h < 40f -> "orange"
            h < 65f -> "yellow"
            h < 160f -> "green"
            h < 190f -> "teal"
            h < 255f -> "blue"
            h < 290f -> "purple"
            else -> "pink"
        }
        return when {
            base == "brown" -> base
            v < 0.45f -> "dark $base"
            s < 0.45f && v > 0.75f -> "light $base"
            else -> base
        }
    }

    private val COLOUR_WORDS = listOf(
        "red", "orange", "yellow", "golden", "gold", "green", "teal", "turquoise", "blue", "purple",
        "violet", "pink", "brown", "black", "white", "grey", "gray", "silver",
    )

    /** Front layer = "in the foreground", back = "in the background", the rest "in the middle distance". */
    internal fun depthPhrase(sketch: Sketch, layerId: Long): String {
        val r = sketch.depthRank(layerId)
        val n = sketch.layers.size
        return when {
            r == n - 1 -> "in the foreground"
            r == 0 -> "in the background"
            else -> "in the middle distance"
        }
    }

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
