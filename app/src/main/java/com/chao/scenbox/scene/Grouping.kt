package com.chao.scenbox.scene

import kotlin.math.cos
import kotlin.math.sin

/**
 * Island grouping — ported from the web app's final behaviour.
 *
 * An island is a parent. Anything resting on it (pavilion, pine,
 * lantern, shrine) is its child and MUST move with it — including
 * pitch and roll, not just yaw. The web app shipped a bug here once
 * (pitch/roll left riders behind); this implementation rotates riders
 * with a full rigid transform about the island centre.
 *
 * Rules:
 * - Move / lift / yaw / pitch / roll the island -> all riders follow,
 *   keeping their offset and turning with the island.
 * - Drag a rider on its own -> it moves alone; dragging it off an
 *   island ungroups it, dropping it on another island re-parents it.
 * - Delete an island -> its riders become top-level (ungrouped).
 */

object Grouping {

    /** Assign a parent: the smallest island whose top the object rests on. */
    fun computeParent(obj: SceneObject, scene: Scene): String? {
        if (obj.kind == ObjectKind.ISLAND) return null
        val candidates = scene.objects.filter { it.kind == ObjectKind.ISLAND }
            .filter { island ->
                val top = island.position.y + island.size.y / 2f
                val resting = obj.position.y - obj.size.y / 2f
                // Resting within 1.35 units of the island top, centre inside footprint.
                kotlin.math.abs(resting - top) < 1.35f &&
                    kotlin.math.abs(obj.position.x - island.position.x) <= island.size.x / 2f &&
                    kotlin.math.abs(obj.position.z - island.position.z) <= island.size.z / 2f
            }
        return candidates.minByOrNull { it.size.x * it.size.z }?.id
    }

    fun descendantsOf(scene: Scene, parentId: String): List<SceneObject> =
        scene.objects.filter { it.parentId == parentId }

    /**
     * Apply a parent transform delta to a rider, rotating its offset
     * about the parent centre with the full yaw+pitch+roll rotation.
     * Rotation order matches the editor: yaw (Y) then pitch (X) then roll (Z).
     */
    fun transformRider(
        rider: SceneObject,
        parentBefore: SceneObject,
        parentAfter: SceneObject,
    ): SceneObject {
        val offset = rider.position - parentBefore.position
        val newOffset = rotateOffset(offset, parentBefore.rotation, parentAfter.rotation)
        return rider.copy(
            // parentAfter.position already includes the island's move,
            // so the rider keeps its (rotated) offset from the new centre.
            position = parentAfter.position + newOffset,
            // Compose the rotations, don't add the angles: adding
            // yaw/pitch/roll deltas is only right when the island turns
            // about ONE axis. Pitch an island that is already yawed and
            // the summed angles tilt the pavilion the wrong way, so it
            // no longer sits flat on the deck it rides on.
            rotation = toEuler(multiply(
                multiply(rotationMatrix(parentAfter.rotation), transpose(rotationMatrix(parentBefore.rotation))),
                rotationMatrix(rider.rotation),
            )),
        )
    }

    /**
     * Inverse of [rotationMatrix] (R = Ry·Rx·Rz), in degrees. From the
     * matrix: m[1][2] = -sin(pitch), m[0][2] / m[2][2] give yaw,
     * m[1][0] / m[1][1] give roll. At pitch ±90° (gimbal lock) roll is
     * folded into yaw.
     */
    internal fun toEuler(m: Array<FloatArray>): Euler {
        val sp = (-m[1][2]).coerceIn(-1f, 1f)
        val pitch = kotlin.math.asin(sp)
        val yaw: Float
        val roll: Float
        if (kotlin.math.abs(sp) < 0.9999f) {
            yaw = kotlin.math.atan2(m[0][2], m[2][2])
            roll = kotlin.math.atan2(m[1][0], m[1][1])
        } else {
            yaw = kotlin.math.atan2(-m[2][0], m[0][0])
            roll = 0f
        }
        val toDeg = 180f / kotlin.math.PI.toFloat()
        return Euler(yaw = yaw * toDeg, pitch = pitch * toDeg, roll = roll * toDeg)
    }

    /** Rotate [v] by the delta between [from] and [to] orientations. */
    fun rotateOffset(v: Vec3, from: Euler, to: Euler): Vec3 {
        // Delta rotation = R(to) * R(from)^-1. For the small angles used
        // in the editor this is computed exactly via matrices below.
        val rTo = rotationMatrix(to)
        val rFrom = rotationMatrix(from)
        val rFromInv = transpose(rFrom)
        val rDelta = multiply(rTo, rFromInv)
        return applyMatrix(rDelta, v)
    }

    fun rotate(v: Vec3, e: Euler): Vec3 = applyMatrix(rotationMatrix(e), v)

    // --- 3x3 rotation matrices, row-major, yaw(Y) * pitch(X) * roll(Z) ---
    internal fun rotationMatrix(e: Euler): Array<FloatArray> {
        val r = e.toRadians()
        val cy = cos(r.yaw); val sy = sin(r.yaw)
        val cp = cos(r.pitch); val sp = sin(r.pitch)
        val cr = cos(r.roll); val sr = sin(r.roll)
        // R = Ry * Rx * Rz
        return arrayOf(
            floatArrayOf(cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp),
            floatArrayOf(cp * sr, cp * cr, -sp),
            floatArrayOf(-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp),
        )
    }

    internal fun transpose(m: Array<FloatArray>): Array<FloatArray> = arrayOf(
        floatArrayOf(m[0][0], m[1][0], m[2][0]),
        floatArrayOf(m[0][1], m[1][1], m[2][1]),
        floatArrayOf(m[0][2], m[1][2], m[2][2]),
    )

    internal fun multiply(a: Array<FloatArray>, b: Array<FloatArray>): Array<FloatArray> =
        Array(3) { i -> FloatArray(3) { j -> a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] } }

    internal fun applyMatrix(m: Array<FloatArray>, v: Vec3): Vec3 = Vec3(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}
