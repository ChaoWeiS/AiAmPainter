@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package com.chao.scenbox

import android.os.Bundle
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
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
            MaterialTheme {
                // Two modes: the 3D layout (shapes + names + camera, live
                // one-step preview — the new main mode, 2026-12-10) and the
                // colour-block painting pad (Chao's original idea).
                var mode by remember { mutableStateOf(Mode.LAYOUT_3D) }
                Column(modifier = Modifier.fillMaxSize().safeDrawingPadding()) {
                    Row(modifier = Modifier.padding(horizontal = 8.dp)) {
                        for (m in Mode.entries) {
                            FilterChip(
                                selected = mode == m,
                                onClick = { mode = m },
                                label = { Text(m.title) },
                                modifier = Modifier.padding(end = 6.dp),
                            )
                        }
                    }
                    when (mode) {
                        Mode.LAYOUT_3D -> LayoutScreen(engine = engine, modelsPresent = modelsOk, sdxs = sdxs)
                        Mode.PAINT -> SketchScreen(engine = engine, modelsPresent = modelsOk)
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
        if (PenInput.handleKey(event)) return true
        return super.dispatchKeyEvent(event)
    }
}
