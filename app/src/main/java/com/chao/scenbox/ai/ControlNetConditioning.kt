package com.chao.scenbox.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import com.chao.scenbox.scene.Grouping
import com.chao.scenbox.scene.ObjectKind
import com.chao.scenbox.scene.Scene
import com.chao.scenbox.scene.SceneObject
import com.chao.scenbox.scene.Vec3
import com.chao.scenbox.ui.SceneCamera
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Turns the 3D box scene into the ControlNet hint image.
 *
 * This is the bridge between Chao's sketch idea and the AI:
 * - The editor's boxes are rendered from the synced camera into a
 *   flat 512x512 image (edges / silhouettes only — the "sketch").
 * - Canny edge detection (thresholds 100 / 200, the values the
 *   scaffold doc records for the Qualcomm ControlNet calibration)
 *   turns it into white edges on black.
 * - That edge map is ControlNet's `image_cond` input (0..1). It pins
 *   the composition — where islands, monoliths and pavilions are —
 *   while the text prompt + style decide what they look like.
 *
 * The render is a pure-CPU software projection (no Filament offscreen
 * render needed): each box's 8 corners are rotated by its yaw/pitch/
 * roll (same rotation order as the editor, via [Grouping.rotate]),
 * projected with the shared camera (44° FOV), and its visible faces
 * are filled with greys shaded by the sun direction, painter-sorted
 * far-to-near, with a dark outline so every face boundary becomes a
 * Canny edge. The cloud sea is backdrop, not a box — it is left out
 * of the hint and carried by the prompt ("sea of clouds") instead.
 *
 * Why Canny, not depth? The Qualcomm precompiled ControlNet is the
 * Canny variant. A depth variant exists in the Nightmare Mobile
 * project (AbrahamPJ/nightmare-sd15-controlnet-qnn, depth/ folder),
 * and depth would carry the sun / height information better — that
 * is a later swap, not a first-build change.
 *
 * Sun direction: Canny carries no lighting. The sun arrow Chao draws
 * becomes text — "sun from the left, low angle, warm light" — plus,
 * here, a directional shade on the hint faces so shadows in the hint
 * fall the right way. Diffusion will still only *approximate*
 * reflections; true physics reflections need the 3D renderer, not
 * the diffusion model. (Established in the earlier feasibility
 * discussion — do not promise otherwise in the UI.)
 */
object ControlNetConditioning {

    const val SIZE = 512

    /** Render the scene's boxes from [scene.camera] into a 512x512 edge sketch. */
    fun renderHint(scene: Scene): Bitmap {
        val flat = renderSceneBitmap(scene)
        return CannyEdgeDetector.detectEdges(flat, SIZE, 100f, 200f)
    }

    /** Flat "clay" render: shaded box faces on black, 512x512. */
    fun renderSceneBitmap(scene: Scene): Bitmap {
        val bitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.BLACK)

        val camera = scene.camera
        val eye = SceneCamera.eyePosition(camera)
        val forward = normalize(camera.target - eye)
        val worldUp = Vec3(0f, 1f, 0f)
        val right = normalize(cross(forward, worldUp))
        val up = cross(right, forward)
        val focal = (SIZE / 2f) / tan(Math.toRadians(camera.fovDeg.toDouble() / 2.0).toFloat())

        // Sun light direction (azimuth from the scene, fixed 35° elevation).
        val sunAz = Math.toRadians(camera.sunAzimuthDeg.toDouble())
        val light = normalize(
            Vec3(sin(sunAz).toFloat(), 0.6f, cos(sunAz).toFloat()),
        )

        // Collect visible faces from every box (except the cloud sea).
        val faces = ArrayList<Face>()
        for (obj in scene.objects) {
            if (obj.kind == ObjectKind.CLOUD_SEA) continue
            val corners = boxCorners(obj)
            for ((cornerIdx, localNormal) in FACES) {
                val worldNormal = Grouping.rotate(localNormal, obj.rotation)
                val faceCenter = Vec3(
                    (corners[cornerIdx[0]].x + corners[cornerIdx[1]].x +
                        corners[cornerIdx[2]].x + corners[cornerIdx[3]].x) / 4f,
                    (corners[cornerIdx[0]].y + corners[cornerIdx[1]].y +
                        corners[cornerIdx[2]].y + corners[cornerIdx[3]].y) / 4f,
                    (corners[cornerIdx[0]].z + corners[cornerIdx[1]].z +
                        corners[cornerIdx[2]].z + corners[cornerIdx[3]].z) / 4f,
                )
                // Back-face cull: only faces turned toward the camera.
                if (dot(worldNormal, eye - faceCenter) <= 0f) continue
                val projected = ArrayList<Pair<Float, Float>>(4)
                var depthSum = 0f
                var behindCamera = false
                for (idx in cornerIdx) {
                    val p = project(corners[idx], eye, forward, right, up, focal)
                    if (p == null) {
                        behindCamera = true
                        break
                    }
                    projected.add(p)
                    depthSum += dot(corners[idx] - eye, forward)
                }
                if (behindCamera || projected.size != 4) continue
                val shade = (80f + 140f * maxOf(0f, dot(worldNormal, light))).toInt().coerceIn(0, 255)
                faces.add(Face(projected, depthSum / 4f, shade))
            }
        }
        // Painter's algorithm: far faces first.
        faces.sortByDescending { it.depth }

        val fillPaint = Paint().apply { style = Paint.Style.FILL; isAntiAlias = true }
        val strokePaint = Paint().apply {
            style = Paint.Style.STROKE
            color = Color.BLACK
            strokeWidth = 1.5f
            isAntiAlias = true
        }
        for (face in faces) {
            val path = Path()
            path.moveTo(face.points[0].first, face.points[0].second)
            for (i in 1 until face.points.size) {
                path.lineTo(face.points[i].first, face.points[i].second)
            }
            path.close()
            fillPaint.color = Color.rgb(face.shade, face.shade, face.shade)
            canvas.drawPath(path, fillPaint)
            canvas.drawPath(path, strokePaint)
        }
        return bitmap
    }

    private data class Face(
        val points: List<Pair<Float, Float>>,
        val depth: Float,
        val shade: Int,
    )

    /** The 6 faces of a box: corner indices + outward local normal. */
    private val FACES: List<Pair<IntArray, Vec3>> = listOf(
        // top (+Y)
        intArrayOf(3, 2, 6, 7) to Vec3(0f, 1f, 0f),
        // bottom (-Y)
        intArrayOf(0, 1, 5, 4) to Vec3(0f, -1f, 0f),
        // front (-Z)
        intArrayOf(0, 3, 2, 1) to Vec3(0f, 0f, -1f),
        // back (+Z)
        intArrayOf(4, 5, 6, 7) to Vec3(0f, 0f, 1f),
        // left (-X)
        intArrayOf(0, 4, 7, 3) to Vec3(-1f, 0f, 0f),
        // right (+X)
        intArrayOf(1, 2, 6, 5) to Vec3(1f, 0f, 0f),
    )

    /** The box's 8 corners in world space, rotated by its Euler angles. */
    private fun boxCorners(obj: SceneObject): List<Vec3> {
        val hx = obj.size.x / 2f
        val hy = obj.size.y / 2f
        val hz = obj.size.z / 2f
        // Index bits: x sign, y sign, z sign (0 = -, 1 = +).
        return listOf(
            Vec3(-hx, -hy, -hz), Vec3(hx, -hy, -hz),
            Vec3(hx, hy, -hz), Vec3(-hx, hy, -hz),
            Vec3(-hx, -hy, hz), Vec3(hx, -hy, hz),
            Vec3(hx, hy, hz), Vec3(-hx, hy, hz),
        ).map { local -> obj.position + Grouping.rotate(local, obj.rotation) }
    }

    /** Pinhole projection to screen pixels, or null if behind the camera. */
    private fun project(
        p: Vec3,
        eye: Vec3,
        forward: Vec3,
        right: Vec3,
        up: Vec3,
        focal: Float,
    ): Pair<Float, Float>? {
        val v = p - eye
        val z = dot(v, forward)
        if (z < 0.5f) return null
        val x = dot(v, right) * focal / z + SIZE / 2f
        val y = SIZE / 2f - dot(v, up) * focal / z
        return x to y
    }

    private fun dot(a: Vec3, b: Vec3): Float = a.x * b.x + a.y * b.y + a.z * b.z

    private fun cross(a: Vec3, b: Vec3): Vec3 = Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )

    private fun normalize(v: Vec3): Vec3 {
        val len = sqrt(dot(v, v))
        return if (len < 1e-6f) Vec3(0f, 0f, 1f) else Vec3(v.x / len, v.y / len, v.z / len)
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
