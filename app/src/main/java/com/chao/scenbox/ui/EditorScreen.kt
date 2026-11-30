package com.chao.scenbox.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.GenerationStage
import com.chao.scenbox.scene.DetailLevel
import com.chao.scenbox.scene.Scene

/**
 * Split screen, mirroring the web prototype:
 *   LEFT  — preview (AI-painted image when ready; flat 3D render until then)
 *   RIGHT — 3D box editor (SceneView / Filament, synced camera)
 *
 * Both panes share ONE CameraState (see scene/SceneModel.kt). There is
 * no separate preview camera.
 *
 * TODOs before this screen is usable (in order):
 * 1. Wire SceneView with CubeNode per SceneObject (verify the CubeNode
 *    API against the pinned SceneView 4.18.0 — the 4.x API moved between
 *    minor versions; do not guess it, check the installed artifact).
 * 2. Feed pointer events through GestureHandler (ui/GestureHandler.kt):
 *    1-finger box move / empty orbit, 2-finger pan / twist, pinch zoom.
 * 3. Inspector panel: position / size / yaw / pitch / roll sliders for
 *    the selected box; island-group badge ("group · N riding").
 * 4. Zoom-level control (Far / Mid / Close) driving Scene.visibleAt().
 * 5. Generation stage badge (Rough / Refining / Detailed / Stopped)
 *    + Stop refining / Full detail buttons, driven by GenerationPipeline.
 * 6. Left pane: show the AI preview bitmap when GenerationPipeline
 *    emits one; until then show the flat Filament render with a
 *    "preview is untextured — AI not ready" note (honest, as in the web app).
 */
@Composable
fun EditorScreen(
    initialScene: Scene,
    engine: DiffusionEngine,
    modelsPresent: Boolean,
) {
    var scene by remember { mutableStateOf(initialScene) }
    var zoom by remember { mutableStateOf(DetailLevel.FAR) }
    var stage by remember { mutableStateOf(GenerationStage.IDLE) }
    var selectedId by remember { mutableStateOf<String?>(null) }

    Column(modifier = Modifier.fillMaxSize()) {
        // Status bar — honest about what works.
        Text(
            text = if (!modelsPresent) {
                "AI models not installed — editor works, generation disabled. See README > Models."
            } else if (!engine.isReady) {
                "Models found — ${engine.statusMessage}"
            } else {
                "NPU ready — stage: $stage"
            },
            modifier = Modifier.fillMaxWidth().padding(8.dp),
        )
        Row(modifier = Modifier.weight(1f)) {
            // LEFT: preview pane (TODO: AI bitmap / flat render)
            Column(modifier = Modifier.weight(1f).padding(8.dp)) {
                Text("Preview — ${scene.name} (camera synced with editor)")
                Text("TODO: preview render + generation badge + Generate / Stop / Full detail buttons")
                Text("Zoom: $zoom — visible boxes: ${scene.visibleAt(zoom).size}")
            }
            // RIGHT: 3D box editor (TODO: SceneView + CubeNodes + gestures)
            Column(modifier = Modifier.weight(1f).padding(8.dp)) {
                Text("3D box editor — TODO: SceneView")
                Text("Selected: ${selectedId ?: "none"}")
                Button(onClick = { /* TODO: zoom in — Far -> Mid -> Close */ }) {
                    Text("Zoom in (details)")
                }
            }
        }
    }
}
