package com.chao.scenbox.layout

import com.chao.scenbox.ai.ControlNetConditioning
import com.chao.scenbox.ai.GenerationRequest
import com.chao.scenbox.sketch.SketchConditioning

/**
 * Prompt from the layout: the style first (CLIP attends most to the
 * start), then each named thing with where it sits on screen, biggest
 * first ("white jade pillars in the center, trees on the left").
 * Objects sharing a name are one phrase covering all of them.
 *
 * One prompt for the whole picture is the known weak spot (look test 3:
 * "pavilion on the cliff top" put buildings on every cliff block);
 * per-object prompts would need regional diffusion on the NPU — later.
 */
object LayoutPrompt {
    private const val TOKEN_BUDGET = 70

    fun build(layout: Layout): String {
        val proj = LayoutRenderer.Projector(layout.camera, LayoutRenderer.RES.toFloat())
        val bounds = LayoutRenderer.screenBounds(layout, proj)
        val groups = layout.objects
            .filter { it.label.isNotBlank() && bounds[it.id] != null }
            .groupBy { it.label.trim().lowercase() }
            .map { (label, objs) ->
                val b = floatArrayOf(1f, 1f, 0f, 0f)
                for (o in objs) {
                    val ob = bounds.getValue(o.id)
                    b[0] = minOf(b[0], ob[0]); b[1] = minOf(b[1], ob[1])
                    b[2] = maxOf(b[2], ob[2]); b[3] = maxOf(b[3], ob[3])
                }
                Triple(label, b, (b[2] - b[0]) * (b[3] - b[1]))
            }
            .sortedByDescending { it.third }
        val style = layout.style.prompt
        var used = ControlNetConditioning.estimateClipTokens(style)
        val parts = mutableListOf<String>()
        for ((label, b, _) in groups) {
            val phrase = "$label ${SketchConditioning.positionPhrase(b)}"
            val cost = ControlNetConditioning.estimateClipTokens(phrase) + 1
            if (used + cost > TOKEN_BUDGET) continue
            parts += phrase
            used += cost
        }
        return (listOf(style) + parts).joinToString(", ")
    }

    /** For the 20-step painter: white edges on black, as its Canny ControlNet expects. */
    fun fullRequest(layout: Layout, control: android.graphics.Bitmap): GenerationRequest = GenerationRequest(
        cannyHint = LayoutRenderer.invert(control),
        prompt = build(layout),
        negativePrompt = "blurry, lowres, text, watermark, deformed, ugly, line art, sketch, monochrome, flat",
        controlStrength = 0.8f,
        controlEnd = 0.6f,
    )
}
