package com.chao.scenbox

import android.os.Bundle
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.QnnDiffusionEngine
import com.chao.scenbox.ai.StubDiffusionEngine
import com.chao.scenbox.sketch.PenInput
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
        setContent {
            MaterialTheme {
                // Main screen: Chao's original idea — drawing pad on the
                // right, spoken labels, AI painting on the left. The 3D
                // box editor (ui/EditorScreen.kt) is kept in the code but
                // no longer shown.
                SketchScreen(
                    engine = engine,
                    modelsPresent = modelsOk,
                )
            }
        }
    }

    /** Xiaomi pen gestures arrive as key events (see sketch/PenInput.kt).
     *  Only pen gesture codes are consumed; everything else (typing in
     *  the label box, back) passes through untouched. */
    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (PenInput.handleKey(event)) return true
        return super.dispatchKeyEvent(event)
    }
}
