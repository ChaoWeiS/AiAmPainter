package com.chao.scenbox.layout

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import com.chao.scenbox.scene.Vec3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Draws a [Layout] the way the AI needs it, ported 1:1 from
 * training/sdxs_looktest3.py (the version that painted well):
 *   hard box    -> crisp black outlines, inner edges included
 *   hard curved -> crisp silhouette only (no facet lines)
 *   soft (any)  -> silhouette band, dilated, blurred (sigma ≈ 4), gain 1.6
 * Black lines on white (the SDXS sketch ControlNet followed that
 * polarity better). Nearer shapes hide farther lines (painter's
 * algorithm + an object-id buffer for the silhouettes).
 *
 * Also used by the editor view: [faces] gives shaded, depth-sorted
 * polygons for any view size, and [hitTest] picks the shape under a finger.
 */
object LayoutRenderer {
    const val RES = 512

    // ---------------- camera ----------------

    class Projector(cam: LayoutCamera, val size: Float) {
        val eye: Vec3 = cam.eye
        private val f: FloatArray
        private val r: FloatArray
        private val u: FloatArray
        val focal: Float = (size / 2f) / tan(Math.toRadians(cam.fovDeg / 2.0)).toFloat()

        init {
            val t = cam.target
            f = norm(floatArrayOf(t.x - eye.x, t.y - eye.y, t.z - eye.z))
            r = norm(cross(f, floatArrayOf(0f, 1f, 0f)))
            u = cross(r, f)
        }

        /** World -> screen; writes (sx, sy) at out[i], out[i+1]; returns depth, or -1 if behind. */
        fun project(x: Float, y: Float, z: Float, out: FloatArray, i: Int): Float {
            val vx = x - eye.x; val vy = y - eye.y; val vz = z - eye.z
            val d = vx * f[0] + vy * f[1] + vz * f[2]
            if (d <= 0.05f) return -1f
            out[i] = size / 2f + focal * (vx * r[0] + vy * r[1] + vz * r[2]) / d
            out[i + 1] = size / 2f - focal * (vx * u[0] + vy * u[1] + vz * u[2]) / d
            return d
        }

        /** Where the ray through screen point (sx, sy) meets the plane y = [planeY]. */
        fun pointOnPlane(sx: Float, sy: Float, planeY: Float): Vec3? {
            val a = (sx - size / 2f) / focal
            val b = -(sy - size / 2f) / focal
            val dx = f[0] + a * r[0] + b * u[0]
            val dy = f[1] + a * r[1] + b * u[1]
            val dz = f[2] + a * r[2] + b * u[2]
            if (abs(dy) < 1e-4f) return null
            val t = (planeY - eye.y) / dy
            if (t <= 0f || t > 500f) return null
            return Vec3(eye.x + t * dx, planeY, eye.z + t * dz)
        }

        /** Camera right / forward on the ground, for panning. */
        val groundRight: Vec3 get() = Vec3(r[0], 0f, r[2])
        val groundForward: Vec3 get() { val n = norm(floatArrayOf(f[0], 0f, f[2])); return Vec3(n[0], 0f, n[2]) }
    }

    // ---------------- meshes (unit shapes, -0.5..0.5) ----------------

    private val meshCache = HashMap<Shape, List<Array<FloatArray>>>()

    fun mesh(shape: Shape): List<Array<FloatArray>> = meshCache.getOrPut(shape) {
        fun ring(y: Float, rad: Float, n: Int, offset: Double = 0.0) = Array(n) { i ->
            val a = 2 * PI * i / n + offset
            floatArrayOf((rad * cos(a)).toFloat(), y, (rad * sin(a)).toFloat())
        }
        when (shape) {
            Shape.BOX -> {
                val c = Array(8) { i ->
                    floatArrayOf(if (i and 4 != 0) .5f else -.5f, if (i and 2 != 0) .5f else -.5f, if (i and 1 != 0) .5f else -.5f)
                }
                listOf(intArrayOf(0, 1, 3, 2), intArrayOf(4, 5, 7, 6), intArrayOf(0, 1, 5, 4),
                    intArrayOf(2, 3, 7, 6), intArrayOf(0, 2, 6, 4), intArrayOf(1, 3, 7, 5))
                    .map { q -> Array(4) { c[q[it]] } }
            }
            Shape.CYLINDER -> {
                val n = 20; val b = ring(-.5f, .5f, n); val t = ring(.5f, .5f, n)
                listOf(b, t) + (0 until n).map { i -> arrayOf(b[i], b[(i + 1) % n], t[(i + 1) % n], t[i]) }
            }
            Shape.CONE, Shape.PYRAMID -> {
                val n = if (shape == Shape.CONE) 20 else 4
                // A pyramid's square base fills the shape's footprint.
                val b = if (shape == Shape.CONE) ring(-.5f, .5f, n) else ring(-.5f, .5f * sqrt(2f), n, PI / 4)
                val tip = floatArrayOf(0f, .5f, 0f)
                listOf(b) + (0 until n).map { i -> arrayOf(b[i], b[(i + 1) % n], tip) }
            }
            Shape.SPHERE -> {
                val n = 20; val rows = 10
                (0 until rows).flatMap { j ->
                    val a0 = PI * j / rows - PI / 2; val a1 = PI * (j + 1) / rows - PI / 2
                    val r0 = ring((.5 * sin(a0)).toFloat(), (.5 * cos(a0)).toFloat(), n)
                    val r1 = ring((.5 * sin(a1)).toFloat(), (.5 * cos(a1)).toFloat(), n)
                    (0 until n).map { i -> arrayOf(r0[i], r0[(i + 1) % n], r1[(i + 1) % n], r1[i]) }
                }
            }
        }
    }

    // ---------------- faces ----------------

    class Face(val depth: Float, val pts: FloatArray, val objIndex: Int, val shade: Float)

    private val LIGHT = norm(floatArrayOf(-0.4f, 0.85f, -0.5f))

    /** All visible polygons, sorted far -> near. */
    fun faces(layout: Layout, proj: Projector): List<Face> {
        val out = ArrayList<Face>()
        layout.objects.forEachIndexed { oi, o ->
            val rm = rotation(o.yaw, o.roll)
            val c = o.center
            for (poly in mesh(o.shape)) {
                val pts = FloatArray(poly.size * 2)
                val world = Array(poly.size) { FloatArray(3) }
                var depth = 0f
                var ok = true
                for ((k, p) in poly.withIndex()) {
                    val sx = p[0] * o.size.x; val sy = p[1] * o.size.y; val sz = p[2] * o.size.z
                    val wx = c.x + rm[0] * sx + rm[1] * sy + rm[2] * sz
                    val wy = c.y + rm[3] * sx + rm[4] * sy + rm[5] * sz
                    val wz = c.z + rm[6] * sx + rm[7] * sy + rm[8] * sz
                    world[k][0] = wx; world[k][1] = wy; world[k][2] = wz
                    val d = proj.project(wx, wy, wz, pts, k * 2)
                    if (d < 0f) { ok = false; break }
                    depth += d
                }
                if (!ok) continue
                // Lambert shade, with the normal pointing away from the shape's centre.
                var n = norm(cross(sub(world[1], world[0]), sub(world[2], world[0])))
                val fc = FloatArray(3) { a -> world.sumOf { it[a].toDouble() }.toFloat() / world.size }
                if (dot(n, floatArrayOf(fc[0] - c.x, fc[1] - c.y, fc[2] - c.z)) < 0f) n = floatArrayOf(-n[0], -n[1], -n[2])
                val shade = 0.45f + 0.55f * max(0f, dot(n, LIGHT))
                out += Face(depth / poly.size, pts, oi, shade)
            }
        }
        out.sortByDescending { it.depth }
        return out
    }

    /** Topmost shape under (x, y) in view coordinates, or null. */
    fun hitTest(layout: Layout, proj: Projector, x: Float, y: Float): Int? {
        val fs = faces(layout, proj)
        for (i in fs.indices.reversed()) {
            if (inside(fs[i].pts, x, y)) return layout.objects[fs[i].objIndex].id
        }
        return null
    }

    /** Each object's screen box as fractions [left, top, right, bottom], for the prompt. */
    fun screenBounds(layout: Layout, proj: Projector): Map<Int, FloatArray> {
        val res = HashMap<Int, FloatArray>()
        for (f in faces(layout, proj)) {
            val id = layout.objects[f.objIndex].id
            val b = res.getOrPut(id) { floatArrayOf(1e9f, 1e9f, -1e9f, -1e9f) }
            for (k in f.pts.indices step 2) {
                b[0] = min(b[0], f.pts[k]); b[1] = min(b[1], f.pts[k + 1])
                b[2] = max(b[2], f.pts[k]); b[3] = max(b[3], f.pts[k + 1])
            }
        }
        for (b in res.values) for (k in 0..3) b[k] = (b[k] / proj.size).coerceIn(0f, 1f)
        return res.filterValues { it[2] > it[0] && it[3] > it[1] }
    }

    // ---------------- the AI's control image ----------------

    fun renderControl(layout: Layout): Bitmap {
        val proj = Projector(layout.camera, RES.toFloat())
        val fs = faces(layout, proj)
        val lines = Bitmap.createBitmap(RES, RES, Bitmap.Config.ARGB_8888)
        val ids = Bitmap.createBitmap(RES, RES, Bitmap.Config.ARGB_8888)
        val lc = Canvas(lines).apply { drawColor(Color.WHITE) }
        val ic = Canvas(ids).apply { drawColor(Color.BLACK) }
        val fill = Paint().apply { style = Paint.Style.FILL; color = Color.WHITE; isAntiAlias = false }
        val stroke = Paint().apply {
            style = Paint.Style.STROKE; color = Color.BLACK; strokeWidth = 3f; isAntiAlias = true
            strokeJoin = Paint.Join.MITER
        }
        val idPaint = Paint().apply { style = Paint.Style.FILL; isAntiAlias = false }
        val path = Path()
        // 0 = hard box (outlines drawn now), 1 = hard curved, 2 = soft
        val kind = IntArray(layout.objects.size) { i ->
            val o = layout.objects[i]
            when { o.soft -> 2; o.shape == Shape.BOX -> 0; else -> 1 }
        }
        for (f in fs) {
            path.reset()
            path.moveTo(f.pts[0], f.pts[1])
            for (k in 2 until f.pts.size step 2) path.lineTo(f.pts[k], f.pts[k + 1])
            path.close()
            lc.drawPath(path, fill)
            if (kind[f.objIndex] == 0) lc.drawPath(path, stroke)
            idPaint.color = (0xFF shl 24) or (f.objIndex + 1)
            ic.drawPath(path, idPaint)
        }

        val n = RES * RES
        val idPx = IntArray(n).also { ids.getPixels(it, 0, RES, 0, 0, RES, RES) }
        for (i in 0 until n) idPx[i] = idPx[i] and 0xFFFFFF
        val hard = BooleanArray(n)
        val soft = FloatArray(n)
        val win = IntArray(9)
        for (y in 1 until RES - 1) for (x in 1 until RES - 1) {
            var lo = Int.MAX_VALUE; var hi = Int.MIN_VALUE; var w = 0
            for (dy in -1..1) for (dx in -1..1) {
                val v = idPx[(y + dy) * RES + x + dx]
                win[w++] = v; if (v < lo) lo = v; if (v > hi) hi = v
            }
            if (lo == hi) continue
            for (k in 0 until 9) {
                val id = win[k]
                if (id == 0) continue
                when (kind.getOrElse(id - 1) { 0 }) {
                    1 -> hard[y * RES + x] = true
                    2 -> soft[y * RES + x] = 255f
                }
            }
        }
        val s = blur(dilate(soft))
        val px = IntArray(n).also { lines.getPixels(it, 0, RES, 0, 0, RES, RES) }
        for (i in 0 until n) {
            var v = px[i] and 0xFF
            if (hard[i]) v = 0
            val sv = 255 - min(255f, s[i] * 1.6f).toInt()
            if (sv < v) v = sv
            px[i] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        lines.setPixels(px, 0, RES, 0, 0, RES, RES)
        ids.recycle()
        return lines
    }

    /** White lines on black, for the 20-step painter's Canny ControlNet. */
    fun invert(b: Bitmap): Bitmap {
        val px = IntArray(b.width * b.height).also { b.getPixels(it, 0, b.width, 0, 0, b.width, b.height) }
        for (i in px.indices) px[i] = (px[i] and 0xFF000000.toInt()) or (px[i].inv() and 0xFFFFFF)
        return Bitmap.createBitmap(px, b.width, b.height, Bitmap.Config.ARGB_8888)
    }

    // ---------------- small helpers ----------------

    private fun dilate(a: FloatArray): FloatArray {
        val o = FloatArray(a.size)
        for (y in 0 until RES) for (x in 0 until RES) {
            var m = 0f
            for (dy in -1..1) for (dx in -1..1) {
                val yy = y + dy; val xx = x + dx
                if (yy in 0 until RES && xx in 0 until RES) m = max(m, a[yy * RES + xx])
            }
            o[y * RES + x] = m
        }
        return o
    }

    /** Three box passes (radius 4, 4, 3) each way ≈ a Gaussian with sigma ≈ 4 (PIL's GaussianBlur(4)). */
    private fun blur(src: FloatArray): FloatArray {
        var a = src
        for (r in intArrayOf(4, 4, 3)) { a = boxPass(a, r, true); a = boxPass(a, r, false) }
        return a
    }

    private fun boxPass(a: FloatArray, r: Int, horizontal: Boolean): FloatArray {
        val o = FloatArray(a.size)
        val w = 2 * r + 1
        for (line in 0 until RES) {
            fun at(i: Int): Float {
                val c = i.coerceIn(0, RES - 1)
                return if (horizontal) a[line * RES + c] else a[c * RES + line]
            }
            var sum = 0f
            for (i in -r..r) sum += at(i)
            for (i in 0 until RES) {
                val idx = if (horizontal) line * RES + i else i * RES + line
                o[idx] = sum / w
                sum += at(i + r + 1) - at(i - r)
            }
        }
        return o
    }

    private fun inside(p: FloatArray, x: Float, y: Float): Boolean {
        var c = false
        val n = p.size / 2
        var j = n - 1
        for (i in 0 until n) {
            val xi = p[i * 2]; val yi = p[i * 2 + 1]; val xj = p[j * 2]; val yj = p[j * 2 + 1]
            if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c
            j = i
        }
        return c
    }

    /** Row-major 3x3: Ry(yaw) · Rz(roll), same as the Python test (pitch 0). */
    private fun rotation(yawDeg: Float, rollDeg: Float): FloatArray {
        val y = Math.toRadians(yawDeg.toDouble()); val r = Math.toRadians(rollDeg.toDouble())
        val cy = cos(y).toFloat(); val sy = sin(y).toFloat(); val cr = cos(r).toFloat(); val sr = sin(r).toFloat()
        // Ry = [[cy,0,sy],[0,1,0],[-sy,0,cy]], Rz = [[cr,-sr,0],[sr,cr,0],[0,0,1]]
        return floatArrayOf(
            cy * cr, -cy * sr, sy,
            sr, cr, 0f,
            -sy * cr, sy * sr, cy,
        )
    }

    private fun cross(a: FloatArray, b: FloatArray) =
        floatArrayOf(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    private fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    private fun sub(a: FloatArray, b: FloatArray) = floatArrayOf(a[0] - b[0], a[1] - b[1], a[2] - b[2])
    private fun norm(a: FloatArray): FloatArray {
        val l = sqrt(dot(a, a)).takeIf { it > 1e-9f } ?: 1f
        return floatArrayOf(a[0] / l, a[1] / l, a[2] / l)
    }
}
