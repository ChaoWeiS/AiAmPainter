package com.chao.scenbox.ai

import android.graphics.Bitmap
import com.chao.scenbox.scene.Scene

/**
 * Turns the 3D box scene into the ControlNet hint image.
 *
 * This is the bridge between Chao's sketch idea and the AI:
 * - The editor's boxes are rendered from the synced camera into a
 *   flat 512x512 image (edges / silhouettes only — the "sketch").
 * - Canny edge detection (OpenCV Canny(img, 100, 200) — the exact
 *   thresholds the Qualcomm ControlNet was calibrated on) turns it
 *   into white edges on black.
 * - That edge map is ControlNet's `image_cond` input (0..1). It pins
 *   the composition — where islands, monoliths and pavilions are —
 *   while the text prompt + style decide what they look like.
 *
 * Why Canny, not depth? The Qualcomm precompiled ControlNet is the
 * Canny variant. A depth variant exists in the Nightmare Mobile
 * project (AbrahamPJ/nightmare-sd15-controlnet-qnn, depth/ folder),
 * and depth would carry the sun / height information better — that
 * is a later swap, not a first-build change.
 *
 * Sun direction: Canny carries no lighting. The sun arrow Chao draws
 * becomes text — "sun from the left, low angle, warm light" — plus,
 * later, a directional light in the 3D render so shadows in the hint
 * image fall the right way. Diffusion will still only *approximate*
 * reflections; true physics reflections need the 3D renderer, not
 * the diffusion model. (Established in the earlier feasibility
 * discussion — do not promise otherwise in the UI.)
 */
object ControlNetConditioning {

    const val SIZE = 512

    /** Render the scene's boxes from [scene.camera] into a 512x512 edge sketch. */
    fun renderHint(scene: Scene): Bitmap {
        // TODO: implement with the same Filament/SceneView offscreen render
        // used for the preview, but with a flat "clay" material + edge
        // outlines only, then run Canny. Until then, callers must not
        // call this — GenerationPipeline checks and reports it.
        throw NotImplementedError(
            "Hint rendering is not implemented yet. It needs the offscreen " +
                "Filament render from the preview view (see EditorScreen TODO)."
        )
    }

    /** Prompt builder: scene objects -> text, style -> style suffix. */
    fun buildPrompt(scene: Scene, style: String): String {
        val objects = scene.objects
            .filter { it.kind.name != "CLOUD_SEA" }
            .joinToString(", ") { it.paintHint }
        val styleSuffix = when (style) {
            "golden-hour" -> "golden hour light, warm low sun, long soft shadows"
            "moonlit-blue" -> "moonlit blue night, cool light, glowing lanterns"
            else -> "soft ink and mist, muted colours, dreamlike, slow light" // ink-mist
        }
        val sun = "sun from azimuth ${scene.camera.sunAzimuthDeg.toInt()} degrees"
        return "celestial Chinese mountain-temple world above a sea of clouds, " +
            "$objects, $styleSuffix, $sun, photorealistic, cinematic"
    }
}
