package com.chao.scenbox.ui

import android.view.MotionEvent
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.GenerationStage
import com.chao.scenbox.scene.DetailLevel
import com.chao.scenbox.scene.Euler
import com.chao.scenbox.scene.Grouping
import com.chao.scenbox.scene.ObjectKind
import com.chao.scenbox.scene.Scene
import com.chao.scenbox.scene.SceneEdit
import com.chao.scenbox.scene.SceneObject
import com.chao.scenbox.scene.Vec3
import io.github.sceneview.SceneView
import io.github.sceneview.math.Position
import io.github.sceneview.math.Rotation
import io.github.sceneview.math.Size
import io.github.sceneview.rememberCameraNode
import io.github.sceneview.rememberEngine
import io.github.sceneview.rememberMaterialLoader
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Split screen, mirroring the web prototype:
 *   LEFT  — preview (AI-painted image when ready; flat 3D render until then)
 *   RIGHT — 3D box editor (SceneView / Filament, synced camera)
 *
 * Both panes share ONE CameraState (see scene/SceneModel.kt): the left
 * preview and the right 3D editor use one camera — same position, angle,
 * distance, target and 44° FOV. There is no separate "preview camera".
 *
 * Wired (SceneView 4.18.0, verified against the 4.18.0 sources jar —
 * NOT guessed; see docs in the code):
 * - One `SceneScope.CubeNode` per visible [SceneObject], material per
 *   kind, selected box in gold. `Node.name` carries the object id, so
 *   the hit-test in [SceneView.onTouchEvent] maps back to the object.
 * - `autoCenterContent = false` — otherwise the library recentres the
 *   whole scene on the content centroid and our placements break.
 * - `cameraManipulator = null` — the built-in orbit manipulator would
 *   overwrite `cameraNode.transform` every frame; we drive the camera
 *   ourselves from CameraState in `onFrame`.
 * - `onTouchEvent` returns true for every event, so SceneView's own
 *   gesture / camera detectors never fight our [GestureHandler] policy.
 * - Camera is driven in `onFrame` (position + lookAt(smooth=false) +
 *   setProjection(44°)) so the FOV is applied after the view attaches.
 *
 * Still TODO (generation, not this step):
 * 5. Generation stage badge + Stop refining / Full detail buttons,
 *    driven by GenerationPipeline.
 * 6. Left pane: show the AI preview bitmap when GenerationPipeline
 *    emits one; until then the flat 3D render + "preview is untextured"
 *    note (honest, as in the web app).
 */

/** Mutable drag state. Kept in a remembered holder (not Compose state)
 *  because the touch callback runs outside recomposition and may hold a
 *  stale closure — it reads scene/camera only through [rememberUpdatedState]
 *  refs and this holder, never through a captured `scene` value. */
private class TouchState {
    var activeBoxId: String? = null
    var lastX: Float = 0f
    var lastY: Float = 0f
    var dragSnapshot: Scene? = null
    var centroidX: Float = 0f
    var centroidY: Float = 0f
    var lastAngleDeg: Float = 0f
    var lastDist: Float = 0f
    var twoFinger: Boolean = false
}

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

    // Refs for the touch callback (see TouchState doc): the first
    // onTouchEvent lambda SceneView captures must still see fresh state.
    val sceneRef = rememberUpdatedState(scene)
    val gestureHandler = remember { GestureHandler() }
    val touch = remember { TouchState() }

    // --- Filament / SceneView resources (created once, main thread) ---
    val filamentEngine = rememberEngine()
    val materialLoader = rememberMaterialLoader(filamentEngine)
    val cameraNode = rememberCameraNode(filamentEngine)
    val materials = remember(materialLoader) {
        mapOf(
            ObjectKind.ISLAND to materialLoader.createColorInstance(
                Color(0.48f, 0.40f, 0.32f), metallic = 0f, roughness = 0.95f),
            ObjectKind.MONOLITH to materialLoader.createColorInstance(
                Color(0.55f, 0.55f, 0.58f), metallic = 0f, roughness = 0.85f),
            ObjectKind.PAVILION to materialLoader.createColorInstance(
                Color(0.65f, 0.25f, 0.20f), metallic = 0f, roughness = 0.7f),
            ObjectKind.WATERFALL to materialLoader.createColorInstance(
                Color(0.55f, 0.75f, 0.9f), metallic = 0f, roughness = 0.3f),
            ObjectKind.CLOUD_SEA to materialLoader.createColorInstance(
                Color(0.95f, 0.95f, 0.98f), metallic = 0f, roughness = 1f),
            ObjectKind.PINE to materialLoader.createColorInstance(
                Color(0.25f, 0.45f, 0.25f), metallic = 0f, roughness = 0.9f),
            ObjectKind.LANTERN to materialLoader.createColorInstance(
                Color(1f, 0.65f, 0.25f), metallic = 0f, roughness = 0.6f),
            ObjectKind.SHRINE to materialLoader.createColorInstance(
                Color(0.60f, 0.55f, 0.45f), metallic = 0f, roughness = 0.85f),
        )
    }
    val selectedMaterial = remember(materialLoader) {
        materialLoader.createColorInstance(
            Color(1f, 0.75f, 0.2f), metallic = 0.3f, roughness = 0.4f)
    }

    val visible = scene.visibleAt(zoom)
    val selected = scene.objects.firstOrNull { it.id == selectedId }

    /** Apply a scene transform, always from the freshest scene. */
    fun updateScene(transform: (Scene) -> Scene) {
        scene = transform(sceneRef.current)
    }

    /** Raw MotionEvent -> GestureHandler policy -> scene/camera edits.
     *  Returns true (consumed) for every event so SceneView's built-in
     *  detectors never also orbit/pan the camera. */
    fun handleTouch(event: MotionEvent, hitResult: io.github.sceneview.collision.HitResult?): Boolean {
        val cam = sceneRef.current.camera
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val hitId = hitResult?.nodeOrNull?.name
                gestureHandler.onPointerDown(1, hitId)
                touch.activeBoxId = hitId
                touch.lastX = event.getX(0)
                touch.lastY = event.getY(0)
                touch.dragSnapshot = sceneRef.current
                touch.twoFinger = false
                if (hitId != null) selectedId = hitId
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                gestureHandler.onPointerDown(2, null)
                // A second finger cancels any box slide already made:
                // restore the pre-drag scene, as the web app does.
                if (gestureHandler.boxDragWasUndone()) {
                    touch.dragSnapshot?.let { scene = it }
                }
                touch.twoFinger = true
                touch.centroidX = (event.getX(0) + event.getX(1)) / 2f
                touch.centroidY = (event.getY(0) + event.getY(1)) / 2f
                touch.lastAngleDeg = twoFingerAngle(event)
                touch.lastDist = twoFingerDistance(event)
            }
            MotionEvent.ACTION_MOVE -> {
                if (event.pointerCount >= 2) {
                    val cx = (event.getX(0) + event.getX(1)) / 2f
                    val cy = (event.getY(0) + event.getY(1)) / 2f
                    val angle = twoFingerAngle(event)
                    val dist = twoFingerDistance(event)
                    if (!touch.twoFinger) {
                        // First move after the second finger landed: seed
                        // the baselines, don't jump.
                        touch.twoFinger = true
                        touch.centroidX = cx; touch.centroidY = cy
                        touch.lastAngleDeg = angle; touch.lastDist = dist
                        return true
                    }
                    val worldPerPx = cam.distance * 0.0016f
                    // Pan: drag the scene with the fingers. Target moves
                    // opposite the centroid, along the ground plane.
                    val panDx = cx - touch.centroidX
                    val panDy = cy - touch.centroidY
                    val right = SceneCamera.groundRight(cam)
                    val toward = SceneCamera.groundTowardCamera(cam)
                    // Twist: rotate the CAMERA angle, never a box.
                    var dAngle = angle - touch.lastAngleDeg
                    if (dAngle > 180f) dAngle -= 360f
                    if (dAngle < -180f) dAngle += 360f
                    // Pinch: zoom by changing camera distance.
                    val scale = if (touch.lastDist > 0f) dist / touch.lastDist else 1f
                    updateScene { current ->
                        val c = current.camera
                        val newTarget = Vec3(
                            c.target.x - right.x * panDx * worldPerPx + toward.x * panDy * worldPerPx,
                            c.target.y,
                            c.target.z - right.z * panDx * worldPerPx + toward.z * panDy * worldPerPx,
                        )
                        current.copy(camera = c.copy(
                            target = newTarget,
                            azimuthDeg = c.azimuthDeg + dAngle,
                            distance = (c.distance / scale).coerceIn(9f, 55f),
                        ))
                    }
                    touch.centroidX = cx; touch.centroidY = cy
                    touch.lastAngleDeg = angle; touch.lastDist = dist
                } else if (gestureHandler.currentMode() == PointerMode.ONE_FINGER_BOX) {
                    val boxId = touch.activeBoxId ?: return true
                    val dx = event.getX(0) - touch.lastX
                    val dy = event.getY(0) - touch.lastY
                    touch.lastX = event.getX(0)
                    touch.lastY = event.getY(0)
                    if (dx == 0f && dy == 0f) return true
                    val worldPerPx = cam.distance * 0.0016f
                    val right = SceneCamera.groundRight(cam)
                    val toward = SceneCamera.groundTowardCamera(cam)
                    val delta = Vec3(
                        right.x * dx * worldPerPx + toward.x * dy * worldPerPx,
                        0f,
                        right.z * dx * worldPerPx + toward.z * dy * worldPerPx,
                    )
                    updateScene { SceneEdit.move(it, boxId, delta) }
                } else if (gestureHandler.currentMode() == PointerMode.ONE_FINGER_ORBIT) {
                    val dx = event.getX(0) - touch.lastX
                    val dy = event.getY(0) - touch.lastY
                    touch.lastX = event.getX(0)
                    touch.lastY = event.getY(0)
                    updateScene { current ->
                        val c = current.camera
                        current.copy(camera = c.copy(
                            azimuthDeg = c.azimuthDeg + dx * 0.35f,
                            elevationDeg = (c.elevationDeg - dy * 0.3f).coerceIn(5f, 70f),
                        ))
                    }
                }
                // Any other mode (e.g. leftover finger after a two-finger
                // gesture) is dead on purpose — it must not move a box.
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP,
            MotionEvent.ACTION_CANCEL -> {
                val wasBoxDrag = gestureHandler.currentMode() == PointerMode.ONE_FINGER_BOX
                val boxId = touch.activeBoxId
                val remaining = if (event.actionMasked == MotionEvent.ACTION_CANCEL) 0
                    else event.pointerCount - 1
                gestureHandler.onPointerUp(remaining)
                touch.twoFinger = false
                touch.activeBoxId = null
                // A rider moved on its own may have left / joined an island.
                if (wasBoxDrag && boxId != null) {
                    updateScene { SceneEdit.reparentRider(it, boxId) }
                }
            }
        }
        return true
    }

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
            // LEFT: preview pane (flat text preview until generation lands)
            Column(modifier = Modifier.weight(0.42f).padding(8.dp)) {
                Text("Preview — ${scene.name} (camera synced with editor)")
                Text("Zoom: $zoom — visible boxes: ${visible.size}")
                Text(
                    "Camera: az ${"%.0f".format(scene.camera.azimuthDeg)}° " +
                        "el ${"%.0f".format(scene.camera.elevationDeg)}° " +
                        "dist ${"%.0f".format(scene.camera.distance)} — FOV ${"%.0f".format(scene.camera.fovDeg)}°",
                )
                Text("Sun: ${"%.0f".format(scene.camera.sunAzimuthDeg)}° — preview is untextured until AI generation lands")
                Row(modifier = Modifier.padding(top = 8.dp)) {
                    Button(onClick = { zoom = DetailLevel.FAR }) { Text("Far") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = { zoom = DetailLevel.MID }) { Text("Mid") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = { zoom = DetailLevel.CLOSE }) { Text("Close") }
                }
                Text("Boxes (tap to select):", modifier = Modifier.padding(top = 8.dp))
                LazyColumn(modifier = Modifier.weight(1f)) {
                    items(visible, key = { it.id }) { obj ->
                        Text(
                            text = (if (obj.id == selectedId) "▸ " else "") +
                                "${obj.name} (${obj.kind.name.lowercase()})",
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { selectedId = obj.id }
                                .padding(vertical = 4.dp),
                        )
                    }
                }
            }

            // RIGHT: 3D box editor + inspector
            Column(modifier = Modifier.weight(0.58f).padding(8.dp)) {
                SceneView(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                    engine = filamentEngine,
                    materialLoader = materialLoader,
                    cameraNode = cameraNode,
                    cameraManipulator = null,
                    autoCenterContent = false,
                    autoFitContent = false,
                    onTouchEvent = { e, hit -> handleTouch(e, hit) },
                    onFrame = {
                        // Drive the shared camera every frame: position +
                        // lookAt + 44° FOV. onFrame runs after the view is
                        // attached, so setProjection actually applies.
                        val cam = sceneRef.current.camera
                        val eye = SceneCamera.eyePosition(cam)
                        cameraNode.position = Position(eye.x, eye.y, eye.z)
                        cameraNode.lookAt(
                            Position(cam.target.x, cam.target.y, cam.target.z),
                            smooth = false,
                        )
                        cameraNode.setProjection(cam.fovDeg.toDouble())
                    },
                ) {
                    visible.forEach { obj ->
                        key(obj.id) {
                            CubeNode(
                                size = Size(obj.size.x, obj.size.y, obj.size.z),
                                position = Position(obj.position.x, obj.position.y, obj.position.z),
                                // SceneView Rotation is Euler degrees:
                                // x = pitch, y = yaw, z = roll.
                                rotation = Rotation(
                                    obj.rotation.pitch,
                                    obj.rotation.yaw,
                                    obj.rotation.roll,
                                ),
                                materialInstance = if (obj.id == selectedId) {
                                    selectedMaterial
                                } else {
                                    materials[obj.kind]
                                },
                                // Node.name carries the object id so the
                                // hit-test maps a tap back to the box.
                                apply = { name = obj.id },
                            )
                        }
                    }
                }
                Inspector(
                    selected = selected,
                    scene = scene,
                    onSceneChange = { newScene -> scene = newScene },
                )
            }
        }
    }
}

private fun twoFingerAngle(event: MotionEvent): Float {
    val dx = event.getX(1) - event.getX(0)
    val dy = event.getY(1) - event.getY(0)
    return (atan2(dy.toDouble(), dx.toDouble()) * 180.0 / PI).toFloat()
}

private fun twoFingerDistance(event: MotionEvent): Float {
    val dx = event.getX(1) - event.getX(0)
    val dy = event.getY(1) - event.getY(0)
    return sqrt(dx * dx + dy * dy)
}

/** Inspector: position / size / yaw / pitch / roll sliders for the
 *  selected box, plus the island-group badge. Edits go through
 *  [SceneEdit] so riders follow their island (full rigid transform). */
@Composable
private fun Inspector(
    selected: SceneObject?,
    scene: Scene,
    onSceneChange: (Scene) -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(250.dp)
            .verticalScroll(rememberScrollState())
            .padding(top = 8.dp),
    ) {
        Text("1 finger on a box: move · empty space: orbit · 2 fingers: pan + twist camera · pinch: zoom")
        if (selected == null) {
            Text("Tap a box in 3D or in the list to select it.")
            return
        }
        val riders = Grouping.descendantsOf(scene, selected.id)
        val parent = selected.parentId?.let { scene.island(it) }
        Text(
            "Selected: ${selected.name} (${selected.kind.name.lowercase()})" +
                when {
                    riders.isNotEmpty() -> " — island · ${riders.size} riding"
                    parent != null -> " — on ${parent.name}"
                    else -> ""
                },
        )
        LabeledSlider("X", selected.position.x, -20f..20f) { v ->
            onSceneChange(SceneEdit.setPosition(scene, selected.id, selected.position.copy(x = v)))
        }
        LabeledSlider("Y (lift)", selected.position.y, -6f..15f) { v ->
            onSceneChange(SceneEdit.setPosition(scene, selected.id, selected.position.copy(y = v)))
        }
        LabeledSlider("Z", selected.position.z, -15f..15f) { v ->
            onSceneChange(SceneEdit.setPosition(scene, selected.id, selected.position.copy(z = v)))
        }
        LabeledSlider("Width", selected.size.x, 0.3f..45f) { v ->
            onSceneChange(SceneEdit.setSize(scene, selected.id, selected.size.copy(x = v)))
        }
        LabeledSlider("Height", selected.size.y, 0.3f..45f) { v ->
            onSceneChange(SceneEdit.setSize(scene, selected.id, selected.size.copy(y = v)))
        }
        LabeledSlider("Depth", selected.size.z, 0.3f..45f) { v ->
            onSceneChange(SceneEdit.setSize(scene, selected.id, selected.size.copy(z = v)))
        }
        LabeledSlider("Yaw", selected.rotation.yaw, -180f..180f) { v ->
            onSceneChange(SceneEdit.setRotation(scene, selected.id, selected.rotation.copy(yaw = v)))
        }
        LabeledSlider("Pitch", selected.rotation.pitch, -90f..90f) { v ->
            onSceneChange(SceneEdit.setRotation(scene, selected.id, selected.rotation.copy(pitch = v)))
        }
        LabeledSlider("Roll", selected.rotation.roll, -90f..90f) { v ->
            onSceneChange(SceneEdit.setRotation(scene, selected.id, selected.rotation.copy(roll = v)))
        }
    }
}

@Composable
private fun LabeledSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit,
) {
    Row(modifier = Modifier.fillMaxWidth()) {
        Text("$label ${"%.1f".format(value)}", modifier = Modifier.width(110.dp))
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = range,
            modifier = Modifier.weight(1f),
        )
    }
}
