package com.chao.scenbox.ui

import com.chao.scenbox.scene.CameraState
import com.chao.scenbox.scene.Vec3
import kotlin.math.cos
import kotlin.math.sin

/**
 * Pure camera math: [CameraState] (azimuth / elevation / distance /
 * target, 44° FOV) -> the camera eye position in world space.
 *
 * Spherical coordinates, Y up, azimuth 0 = camera due +Z of the target
 * (looking back toward -Z), positive azimuth swings toward +X.
 * Kept pure so it can be reasoned about without a device.
 */
object SceneCamera {

    /** Eye position for [camera]; the camera looks at `camera.target`. */
    fun eyePosition(camera: CameraState): Vec3 {
        val az = Math.toRadians(camera.azimuthDeg.toDouble())
        val el = Math.toRadians(camera.elevationDeg.toDouble())
        val d = camera.distance.toDouble()
        val cosEl = cos(el)
        return Vec3(
            (camera.target.x + d * cosEl * sin(az)).toFloat(),
            (camera.target.y + d * sin(el)).toFloat(),
            (camera.target.z + d * cosEl * cos(az)).toFloat(),
        )
    }

    /** Camera "right" vector on the ground plane (for dragging a box). */
    fun groundRight(camera: CameraState): Vec3 {
        val az = Math.toRadians(camera.azimuthDeg.toDouble())
        return Vec3(cos(az).toFloat(), 0f, -sin(az).toFloat())
    }

    /**
     * Ground direction a finger drag "down" moves a box: toward the
     * camera, i.e. the camera's forward direction projected onto the
     * ground plane.
     */
    fun groundTowardCamera(camera: CameraState): Vec3 {
        val az = Math.toRadians(camera.azimuthDeg.toDouble())
        return Vec3(sin(az).toFloat(), 0f, cos(az).toFloat())
    }
}
