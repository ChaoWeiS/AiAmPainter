package com.chao.scenbox.layout

import com.chao.scenbox.scene.Vec3
import com.chao.scenbox.sketch.SketchStyle
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The 3D layout mode (2026-12-10): simple shapes, each with a name,
 * seen through a camera. The AI paints the real things from it.
 *
 * Rules from the look tests on the Legend (training/sdxs_looktest*.py):
 * - HARD objects (buildings, stairs, roads, pillars) are drawn with
 *   crisp outlines; SOFT objects (cars, trees, rocks, people) only as a
 *   lightly blurred silhouette — crisp box edges turned a "Camry" into
 *   a hedge, the soft silhouette gave a real car.
 * - Real shapes matter: a cube canopy stays a cube, a sphere becomes a
 *   tree; a pyramid on round pillars becomes a pavilion roof.
 * - Natural masses (cliffs) read best as a few stacked, tilted shapes.
 */
enum class Shape(val title: String) {
    BOX("Box"), CYLINDER("Cylinder"), SPHERE("Sphere"), CONE("Cone"), PYRAMID("Pyramid");
}

/**
 * One shape. [base] is the bottom centre (x, height of the bottom, z),
 * so "Lift" is simply base.y. Rotation turns about the shape's centre.
 */
data class LayoutObject(
    val id: Int,
    val shape: Shape,
    val base: Vec3,
    val size: Vec3,           // width (x), height (y), depth (z)
    val yaw: Float = 0f,      // turn, degrees
    val roll: Float = 0f,     // tilt sideways, degrees
    val soft: Boolean = false,
    val label: String = "",
) {
    val center: Vec3 get() = Vec3(base.x, base.y + size.y / 2f, base.z)
}

/** Orbit camera: swings around [target]. Same convention as SceneCamera. */
data class LayoutCamera(
    val azimuthDeg: Float = 170f,
    val elevationDeg: Float = 8f,
    val distance: Float = 15f,
    val target: Vec3 = Vec3(0f, 2.8f, 0f),
    val fovDeg: Float = 50f,
) {
    val eye: Vec3
        get() {
            val az = Math.toRadians(azimuthDeg.toDouble())
            val el = Math.toRadians(elevationDeg.toDouble())
            val c = cos(el) * distance
            return Vec3(
                (target.x + c * sin(az)).toFloat(),
                (target.y + distance * sin(el)).toFloat(),
                (target.z + c * cos(az)).toFloat(),
            )
        }

    companion object {
        fun lookingFrom(eye: Vec3, target: Vec3, fov: Float = 50f): LayoutCamera {
            val d = eye - target
            val dist = sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
            val el = Math.toDegrees(kotlin.math.asin((d.y / dist).toDouble())).toFloat()
            val az = Math.toDegrees(atan2(d.x.toDouble(), d.z.toDouble())).toFloat()
            return LayoutCamera(az, el, dist, target, fov)
        }
    }
}

data class Layout(
    val objects: List<LayoutObject> = emptyList(),
    val camera: LayoutCamera = LayoutCamera(),
    val style: SketchStyle = SketchStyle.CELESTIAL,
    val nextId: Int = 1,
) {
    fun byId(id: Int?) = objects.firstOrNull { it.id == id }

    fun add(shape: Shape): Pair<Layout, Int> {
        val t = camera.target
        val o = LayoutObject(
            id = nextId,
            shape = shape,
            base = Vec3(t.x, 0f, t.z),
            size = DEFAULT_SIZE.getValue(shape),
            soft = shape == Shape.SPHERE || shape == Shape.CONE,
        )
        return copy(objects = objects + o, nextId = nextId + 1) to o.id
    }

    fun update(id: Int, f: (LayoutObject) -> LayoutObject) =
        copy(objects = objects.map { if (it.id == id) f(it) else it })

    fun remove(id: Int) = copy(objects = objects.filter { it.id != id })

    fun duplicate(id: Int): Pair<Layout, Int> {
        val o = byId(id) ?: return this to id
        val c = o.copy(id = nextId, base = o.base + Vec3(o.size.x * 1.2f, 0f, 0f))
        return copy(objects = objects + c, nextId = nextId + 1) to c.id
    }

    companion object {
        val DEFAULT_SIZE = mapOf(
            Shape.BOX to Vec3(2f, 2f, 2f),
            Shape.CYLINDER to Vec3(0.5f, 3.6f, 0.5f),
            Shape.SPHERE to Vec3(3f, 3f, 3f),
            Shape.CONE to Vec3(2.2f, 4.5f, 2.2f),
            Shape.PYRAMID to Vec3(6f, 1.8f, 6f),
        )

        /** Look test 3's temple, which painted best — a starting point. */
        fun starterTemple(): Layout {
            var id = 1
            fun o(shape: Shape, x: Float, by: Float, z: Float, w: Float, h: Float, d: Float,
                  soft: Boolean = false, yaw: Float = 0f, label: String) =
                LayoutObject(id++, shape, Vec3(x, by, z), Vec3(w, h, d), yaw = yaw, soft = soft, label = label)
            val objs = mutableListOf(o(Shape.BOX, 0f, 0f, 0f, 8f, .8f, 6f, label = "white jade platform"))
            for (x in listOf(-3f, -1f, 1f, 3f)) objs += o(Shape.CYLINDER, x, .8f, -2f, .5f, 3.6f, .5f, label = "white jade pillars")
            for (x in listOf(-3f, 3f)) objs += o(Shape.CYLINDER, x, .8f, 2f, .5f, 3.6f, .5f, label = "white jade pillars")
            objs += o(Shape.BOX, 0f, 4.4f, 0f, 8.6f, .4f, 6.6f, label = "curved temple roof")
            objs += o(Shape.PYRAMID, 0f, 4.6f, 0f, 9.4f, 1.6f, 7f, label = "curved temple roof")
            for (i in 0 until 4) {
                val depth = .55f * (4 - i)
                objs += o(Shape.BOX, 0f, .2f * i, -3f - depth / 2f, 3.2f, .2f, depth, label = "stone stairs")
            }
            objs += o(Shape.SPHERE, -5f, .3f, 4.5f, 3f, 3.4f, 3f, soft = true, label = "trees")
            objs += o(Shape.SPHERE, 5.3f, .4f, 5.5f, 3.6f, 4f, 3.6f, soft = true, label = "trees")
            return Layout(
                objects = objs,
                camera = LayoutCamera.lookingFrom(Vec3(2.5f, 3f, -14f), Vec3(0f, 2.8f, 0f)),
                nextId = id,
            )
        }
    }
}
