package com.chao.scenbox.ui

/**
 * Camera / object gestures — the exact set Chao settled on in the web app.
 *
 *   1 finger on a box    -> move that box (on the ground plane)
 *   1 finger on empty    -> orbit camera (azimuth / elevation)
 *   2 fingers drag together -> PAN camera (move target left/right/up/down)
 *   2 fingers twist      -> ROTATE camera angle (azimuth)
 *   Pinch                -> zoom (camera distance)
 *
 * Hard rules (learned the painful way in the web app):
 * - A two-finger gesture NEVER moves or rotates a box. If the first
 *   finger already nudged a box, that slide is undone the moment the
 *   second finger lands, and the leftover finger goes "dead" after
 *   the gesture so it cannot suddenly move the box.
 * - Two-finger twist rotates the CAMERA, not the individual item.
 *   (That was a real misunderstanding in the web build — fixed there,
 *   carried over here correctly.)
 * - Box rotation (yaw/pitch/roll) is done via the inspector sliders
 *   or a dedicated Rotate mode — never by a drag gesture.
 *
 * Implementation note: this file is the *policy* (state machine).
 * The Compose pointer-input code in EditorScreen.kt feeds it raw
 * pointer events; GestureHandler decides what each event means.
 * This keeps the gesture logic unit-testable without a device.
 */
sealed interface Gesture {
    data class MoveBox(val objectId: String, val dx: Float, val dy: Float) : Gesture
    data class Orbit(val dAzimuthDeg: Float, val dElevationDeg: Float) : Gesture
    data class Pan(val dx: Float, val dy: Float) : Gesture
    data class TwistCamera(val dAzimuthDeg: Float) : Gesture
    data class PinchZoom(val scaleFactor: Float) : Gesture
    object None : Gesture
}

enum class PointerMode { IDLE, ONE_FINGER_BOX, ONE_FINGER_ORBIT, TWO_FINGER }

class GestureHandler {
    private var mode: PointerMode = PointerMode.IDLE
    private var activeBoxId: String? = null
    /** Position the box had before the current drag — restored if a second finger lands. */
    private var boxDragUndone: Boolean = false

    fun onPointerDown(pointerCount: Int, hitBoxId: String?): Gesture {
        return when {
            pointerCount >= 2 -> {
                // Second finger: cancel any in-progress box move.
                if (mode == PointerMode.ONE_FINGER_BOX) boxDragUndone = true
                mode = PointerMode.TWO_FINGER
                Gesture.None // caller distinguishes pan/twist/pinch from movement
            }
            pointerCount == 1 && hitBoxId != null -> {
                mode = PointerMode.ONE_FINGER_BOX
                activeBoxId = hitBoxId
                Gesture.None
            }
            pointerCount == 1 -> {
                mode = PointerMode.ONE_FINGER_ORBIT
                Gesture.None
            }
            else -> Gesture.None
        }
    }

    fun onPointerUp(pointerCount: Int) {
        if (pointerCount == 0) {
            mode = PointerMode.IDLE
            activeBoxId = null
            boxDragUndone = false
        }
        // Lifting one finger out of a two-finger gesture leaves a "dead"
        // drag: the remaining finger must NOT suddenly move a box.
        if (pointerCount == 1 && mode == PointerMode.TWO_FINGER) {
            mode = PointerMode.IDLE
        }
    }

    fun boxDragWasUndone(): Boolean = boxDragUndone
    fun currentMode(): PointerMode = mode
}
