package com.chao.scenbox.ui

import android.content.Context
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/** Small persisted user settings (Setup panel). */
object AppSettings {
    private const val PREFS = "settings"

    /**
     * Open the mic by itself while you draw something unnamed (or add a new
     * 3D shape), and close it ~5 s after you stop if nothing was said
     * (Chao, 2026-12-11). Off = only the mic button / pen squeeze.
     */
    var listenWhileDrawing by mutableStateOf(true)
        private set

    fun load(context: Context) {
        listenWhileDrawing = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean("listen_while_drawing", true)
    }

    fun setListenWhileDrawing(context: Context, on: Boolean) {
        listenWhileDrawing = on
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean("listen_while_drawing", on).apply()
    }
}

/** How long the auto-opened mic waits after your last stroke. */
const val AUTO_LISTEN_GRACE_MS = 5_000L
