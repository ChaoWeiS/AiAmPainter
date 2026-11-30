package com.chao.scenbox.scene

import kotlin.math.PI

/**
 * Scene model ported 1:1 from the Scene Box Editor web prototype
 * (artifact slug `scene-box-editor`, Three.js).
 *
 * Art-class rule from Chao: everything fits in a box. The 3D editor
 * therefore never shows finished meshes — it shows perspective boxes.
 * The finished look is produced later by the AI generation pipeline
 * (see ai/GenerationPipeline.kt), which paints from the boxes.
 *
 * Hierarchy / zoom rule (from the web app, verified by Chao):
 *   FAR     — big masses only: floating islands, tall monoliths
 *   MID     — + buildings: pavilions, temple, tower
 *   CLOSE   — + details: pines, lanterns, small shrines
 * A detail inside a box (a temple's pillars and steps) is NEVER boxed.
 */

data class Vec3(val x: Float, val y: Float, val z: Float) {
    operator fun plus(o: Vec3) = Vec3(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: Vec3) = Vec3(x - o.x, y - o.y, z - o.z)
    operator fun times(s: Float) = Vec3(x * s, y * s, z * s)
}

/** Yaw = turn left/right, pitch = tilt up/down, roll = tilt sideways. Degrees. */
data class Euler(val yaw: Float = 0f, val pitch: Float = 0f, val roll: Float = 0f) {
    fun toRadians() = Euler(
        yaw = yaw * PI.toFloat() / 180f,
        pitch = pitch * PI.toFloat() / 180f,
        roll = roll * PI.toFloat() / 180f,
    )
}

enum class ObjectKind {
    ISLAND,      // floating island / rock mass — a parent; things sit on it
    MONOLITH,    // tall thin carved stone pillar
    PAVILION,    // pavilion / temple building on an island
    WATERFALL,   // waterfall falling off an island edge
    CLOUD_SEA,   // sea of clouds below — backdrop, not selectable
    PINE,        // tree — detail level only
    LANTERN,     // lantern — detail level only
    SHRINE,      // small shrine — detail level only
}

enum class DetailLevel { FAR, MID, CLOSE }

/** One box in the editor. `parentId` is null for top-level masses. */
data class SceneObject(
    val id: String,
    val name: String,
    val kind: ObjectKind,
    val level: DetailLevel,
    val position: Vec3,          // centre, in scene units
    val size: Vec3,              // width (x), height (y), depth (z)
    val rotation: Euler = Euler(),
    val parentId: String? = null,
    /** Prompt fragment the AI uses when painting this object. */
    val paintHint: String = "",
)

/**
 * Shared camera. The web app's final fix was to SYNC the two views:
 * the left preview and the right 3D editor use one camera — same
 * position, angle, distance, target and 44° FOV. There is no separate
 * "preview camera" any more. Both views render from this state.
 */
data class CameraState(
    val azimuthDeg: Float = -25f,   // swing around the scene
    val elevationDeg: Float = 18f,  // height above the horizon
    val distance: Float = 34f,
    val target: Vec3 = Vec3(0f, 2f, 0f),
    val fovDeg: Float = 44f,
    val sunAzimuthDeg: Float = 35f, // sun direction — Chao's circle+arrow
)

data class Scene(
    val name: String,
    val objects: List<SceneObject>,
    val camera: CameraState = CameraState(),
    val style: String = "dream-temple", // ink-mist | golden-hour | moonlit-blue
) {
    fun island(id: String) = objects.firstOrNull { it.id == id }
    fun childrenOf(parentId: String) = objects.filter { it.parentId == parentId }
    fun visibleAt(zoom: DetailLevel): List<SceneObject> = when (zoom) {
        DetailLevel.FAR -> objects.filter { it.level == DetailLevel.FAR }
        DetailLevel.MID -> objects.filter { it.level != DetailLevel.CLOSE }
        DetailLevel.CLOSE -> objects
    }
}
