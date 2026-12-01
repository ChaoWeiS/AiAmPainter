package com.chao.scenbox.sketch

import android.view.InputDevice
import android.view.KeyEvent
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow

/**
 * Pen gestures for the Xiaomi Focus Pen / Focus Pen Pro (Pad 8 Pro).
 *
 *   Double press  -> toggle pen / eraser
 *   Squeeze (grip)-> "Name it" (start / stop listening)
 *   Slide up/down -> brush bigger / smaller
 *
 * How they reach an app (NOT yet verified on Chao's Pad — the debug line
 * on the sketch screen shows what actually arrives):
 * - HyperOS's pencil engine delivers Focus Pen Pro gestures as GAMEPAD
 *   key codes: BUTTON_7 = squeeze, BUTTON_8 = double press,
 *   BUTTON_9 / BUTTON_10 = slide up / down (per the Readest Android
 *   integration; BUTTON_9 as slide-up is inferred, and other apps found
 *   double press unreliable).
 * - Pens with real side buttons, and Android 14+'s standard stylus keys,
 *   send KEYCODE_STYLUS_BUTTON_PRIMARY / SECONDARY / TERTIARY / TAIL.
 * - A side button held while touching, or the pen's eraser end, is
 *   handled in the canvas itself (pointer buttons / eraser tool type).
 *
 * Chao may need to set the pen's actions first: Settings › Stylus &
 * keyboard › Stylus › Actions — give Pinch and Double press any action
 * other than "Off" (and not "Show shortcut panel"), different from each
 * other. That's what makes HyperOS pass them on to non-Xiaomi apps.
 *
 * MainActivity.dispatchKeyEvent forwards key events here; only the codes
 * below are consumed, so typing in the label box is never affected.
 */
enum class PenGesture { DOUBLE_TAP, SQUEEZE, SLIDE_UP, SLIDE_DOWN, TOGGLE_ERASER }

object PenInput {

    private val _gestures = MutableSharedFlow<PenGesture>(extraBufferCapacity = 16)
    val gestures: SharedFlow<PenGesture> = _gestures

    /** Last pen-ish input seen, for the on-screen debug line. */
    var lastSeen by mutableStateOf<String?>(null)
        private set

    fun noteSeen(text: String) {
        lastSeen = text
    }

    /** Returns true if the key was a pen gesture (and was consumed). */
    fun handleKey(event: KeyEvent): Boolean {
        val gesture = when (event.keyCode) {
            KeyEvent.KEYCODE_BUTTON_8 -> PenGesture.DOUBLE_TAP
            KeyEvent.KEYCODE_BUTTON_7 -> PenGesture.SQUEEZE
            KeyEvent.KEYCODE_BUTTON_9 -> PenGesture.SLIDE_UP
            KeyEvent.KEYCODE_BUTTON_10 -> PenGesture.SLIDE_DOWN
            KEYCODE_STYLUS_BUTTON_PRIMARY -> PenGesture.DOUBLE_TAP
            KEYCODE_STYLUS_BUTTON_SECONDARY -> PenGesture.SQUEEZE
            KEYCODE_STYLUS_BUTTON_TERTIARY -> PenGesture.TOGGLE_ERASER
            KEYCODE_STYLUS_BUTTON_TAIL -> PenGesture.TOGGLE_ERASER
            else -> null
        }
        if (gesture == null) {
            // Unknown key from a stylus: show it, so a new mapping can be added.
            if (isStylusSource(event) && event.action == KeyEvent.ACTION_DOWN) {
                lastSeen = "unmapped key ${KeyEvent.keyCodeToString(event.keyCode)} from ${deviceName(event)}"
            }
            return false
        }
        // Gamepad codes from a REAL game controller are not the pen.
        if (event.keyCode in KeyEvent.KEYCODE_BUTTON_7..KeyEvent.KEYCODE_BUTTON_10 &&
            looksLikeGameController(event)
        ) {
            return false
        }
        if (event.action == KeyEvent.ACTION_DOWN && event.repeatCount == 0) {
            lastSeen = "${gesture.name.lowercase().replace('_', ' ')} " +
                "(${KeyEvent.keyCodeToString(event.keyCode)} from ${deviceName(event)})"
            _gestures.tryEmit(gesture)
        }
        return true
    }

    private fun deviceName(event: KeyEvent): String = event.device?.name ?: "device ${event.deviceId}"

    private fun isStylusSource(event: KeyEvent): Boolean =
        (event.source and InputDevice.SOURCE_STYLUS) == InputDevice.SOURCE_STYLUS ||
            deviceName(event).contains("pen", ignoreCase = true) ||
            deviceName(event).contains("stylus", ignoreCase = true)

    private fun looksLikeGameController(event: KeyEvent): Boolean {
        val name = deviceName(event).lowercase()
        if ("pen" in name || "stylus" in name || "touch" in name) return false
        return "controller" in name || "gamepad" in name || "xbox" in name ||
            "dualsense" in name || "joystick" in name
    }

    // KeyEvent.KEYCODE_STYLUS_BUTTON_* are API 34; literal values keep
    // minSdk 28 builds independent of the new fields.
    private const val KEYCODE_STYLUS_BUTTON_PRIMARY = 308
    private const val KEYCODE_STYLUS_BUTTON_SECONDARY = 309
    private const val KEYCODE_STYLUS_BUTTON_TERTIARY = 310
    private const val KEYCODE_STYLUS_BUTTON_TAIL = 311
}
