package com.chao.scenbox

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.StubDiffusionEngine
import com.chao.scenbox.scene.DreamTempleScene
import com.chao.scenbox.ui.EditorScreen

/**
 * Entry point. Landscape-first: the Pad 8 Pro is used as a drawing /
 * editing surface, and the web prototype was a left/right split.
 *
 * First-run behaviour (scaffold): shows the editor with the Dream
 * Temple scene and a banner stating the AI engine status. Generation
 * buttons are disabled until ModelManager.allPresent() is true AND
 * the QNN engine loads — see ai/QnnDiffusionEngine.kt.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val scene = DreamTempleScene.build()
        val modelsOk = ModelManager.allPresent(this)
        // Swap StubDiffusionEngine for QnnDiffusionEngine once load()
        // is implemented and tested on-device. Do NOT swap it early:
        // a half-wired QNN engine that crashes on launch is worse
        // than an honest "not ready yet" banner.
        val engine = StubDiffusionEngine()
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
