@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package com.chao.scenbox

import android.os.Bundle
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.RowScope
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.HelpOutline
import androidx.compose.material.icons.outlined.Brush
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.Surface
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.QnnDiffusionEngine
import com.chao.scenbox.ai.SdxsEngine
import com.chao.scenbox.ai.StubDiffusionEngine
import com.chao.scenbox.sketch.PenInput
import com.chao.scenbox.ui.LayoutScreen
import com.chao.scenbox.ui.LocalShowLabels
import com.chao.scenbox.ui.ToolIcon
import com.chao.scenbox.ui.SketchScreen

/**
 * Entry point. Landscape-first: the Pad 8 Pro is used as a drawing /
 * editing surface, and the web prototype was a left/right split.
 *
 * First-run behaviour: shows the sketch pad (draw + name things by
 * voice) and a banner stating the AI engine status. Generation buttons are
 * disabled until ModelManager.allPresent() is true AND the QNN engine
 * loads — see ai/QnnDiffusionEngine.kt. The engine is loaded from
 * EditorScreen (LaunchedEffect) so a slow model load never blocks
 * launch; if loading fails, the banner says so and the editor still
 * works. Generation is NOT claimed to work until a smoke test has
 * run on the Pad.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        com.chao.scenbox.ui.AppSettings.load(this)
        val modelsOk = ModelManager.allPresent(this)
        // Real QNN engine when the model bundles are sideloaded,
        // honest stub otherwise. The engine does no heavy work in its
        // constructor — sessions are created in load(), called from
        // EditorScreen — so swapping here cannot crash launch.
        val engine: DiffusionEngine = if (modelsOk) {
            QnnDiffusionEngine(applicationContext)
        } else {
            StubDiffusionEngine()
        }
        val sdxs = SdxsEngine(applicationContext)
        setContent {
            MaterialTheme(colorScheme = if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()) {
                // Two personas, Affinity-style: 3D layout (shapes + names +
                // camera, live one-step preview) and Paint (colour blocks in
                // layers). "?" shows every icon's name for a while.
                var mode by remember { mutableStateOf(Mode.LAYOUT_3D) }
                var showLabels by remember { mutableStateOf(false) }
                val personas: @Composable RowScope.() -> Unit = {
                    ToolIcon(Icons.Outlined.ViewInAr, "3D layout", { mode = Mode.LAYOUT_3D }, selected = mode == Mode.LAYOUT_3D)
                    ToolIcon(Icons.Outlined.Brush, "Paint", { mode = Mode.PAINT }, selected = mode == Mode.PAINT)
                }
                val help: @Composable RowScope.() -> Unit = {
                    ToolIcon(Icons.AutoMirrored.Outlined.HelpOutline, if (showLabels) "Hide icon names" else "Show icon names",
                        { showLabels = !showLabels }, selected = showLabels)
                }
                Surface(color = MaterialTheme.colorScheme.background, modifier = Modifier.fillMaxSize()) {
                    CompositionLocalProvider(LocalShowLabels provides showLabels) {
                        Column(modifier = Modifier.fillMaxSize().safeDrawingPadding()) {
                            when (mode) {
                                Mode.LAYOUT_3D -> LayoutScreen(engine = engine, modelsPresent = modelsOk, sdxs = sdxs, personas = personas, help = help)
                                Mode.PAINT -> SketchScreen(engine = engine, modelsPresent = modelsOk, personas = personas, help = help)
                            }
                        }
                    }
                }
            }
        }
    }

    private enum class Mode(val title: String) { LAYOUT_3D("3D layout"), PAINT("Colour painting") }

    /** Xiaomi pen gestures arrive as key events (see sketch/PenInput.kt).
     *  Only pen gesture codes are consumed; everything else (typing in
     *  the label box, back) passes through untouched. */
    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        // Hold space (keyboard) to pan the workspace, like Affinity / Photoshop.
        // Not consumed, so typing a space in a name field still works.
        if (event.keyCode == KeyEvent.KEYCODE_SPACE) {
            com.chao.scenbox.ui.KeyState.spaceDown = event.action != KeyEvent.ACTION_UP
        }
        if (PenInput.handleKey(event)) return true
        return super.dispatchKeyEvent(event)
    }
}
