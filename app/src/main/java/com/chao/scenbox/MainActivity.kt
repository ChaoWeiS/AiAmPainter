package com.chao.scenbox

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.QnnDiffusionEngine
import com.chao.scenbox.ai.StubDiffusionEngine
import com.chao.scenbox.scene.DreamTempleScene
import com.chao.scenbox.ui.EditorScreen

/**
 * Entry point. Landscape-first: the Pad 8 Pro is used as a drawing /
 * editing surface, and the web prototype was a left/right split.
 *
 * First-run behaviour: shows the editor with the Dream Temple scene
 * and a banner stating the AI engine status. Generation buttons are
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
        val scene = DreamTempleScene.build()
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
                EditorScreen(
                    initialScene = scene,
                    engine = engine,
                    modelsPresent = modelsOk,
                )
            }
        }
    }
}
