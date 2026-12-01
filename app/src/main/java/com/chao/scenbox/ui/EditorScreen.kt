package com.chao.scenbox.ui

import android.view.MotionEvent
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateRotation
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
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
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.awaitEachGesture
import androidx.compose.ui.input.pointer.awaitFirstDown
import androidx.compose.ui.input.pointer.awaitPointerEvent
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.GenerationPipeline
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
 * - Two-finger camera moves go through a synchronous [SceneHolder],
 *   NOT through `rememberUpdatedState`: touch ACTION_MOVE events arrive
 *   faster than recomposition, and two-finger deltas are incremental —
 *   applying each delta to a stale base scene lost every earlier delta,
 *   so pinch/pan looked dead on device while 1-finger drags (bigger
 *   deltas, partial accumulation) seemed to work. The holder is updated
 *   synchronously on every touch event, so deltas accumulate correctly.
 * - The left preview pane has its own transform-gesture handler
 *   (drag pans, pinch zooms, twist rotates the same shared camera) for
 *   fingers that land on the left instead of the 3D view, plus on-screen
 *   Zoom in/out and Pan buttons as a fallback if gestures ever fail.
 *   It is an explicit awaitEachGesture loop, not detectTransformGestures:
 *   that API has no gesture-end callback in Compose 1.7, and the
 *   pipeline must be notified once, when the gesture ends.
 *
 * Generation wired (QNN engine step — NOT tested on device yet):
 * - Generation stage badge + Generate / Stop / Full detail buttons
 *   in the left pane, driven by GenerationPipeline's StateFlow.
 * - Left pane shows the AI preview bitmap when the pipeline emits
 *   one; until then the flat 3D render + "preview is untextured"
 *   note (honest, as in the web app).
 * - A box edit (drag end / inspector slider release) cancels
 *   refining and restarts at rough; a camera-only move restarts
 *   rough too, flagged "View changed". Do NOT claim generation
 *   works until a smoke test has run on the Pad.
 */

/** Mutable drag state. Kept in a remembered holder (not Compose state)
 *  because the touch callback runs outside recomposition and may hold a
 *  stale closure — it reads scene/camera only through [SceneHolder]
 *  and this holder, never through a captured `scene` value. */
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
    /** True once the current gesture actually moved (not just a tap). */
    var moved: Boolean = false
}

/** The current scene, updated synchronously. Compose `scene` state is
 *  kept in sync for recomposition, but touch handlers must read/write
 *  this holder: `rememberUpdatedState` only refreshes on recomposition,
 *  which lags touch events, and incremental two-finger deltas applied
 *  to a stale base scene never accumulate (pinch/pan looked dead). */
private class SceneHolder(var current: Scene)

@Composable
fun EditorScreen(
    initialScene: Scene,
    engine: DiffusionEngine,
    modelsPresent: Boolean,
) {
    var scene by remember { mutableStateOf(initialScene) }
    var zoom by remember { mutableStateOf(DetailLevel.FAR) }
    var selectedId by remember { mutableStateOf<String?>(null) }

    // Generation pipeline: drives the QNN engine, observed as state.
    // The engine loads (when models are present) in the LaunchedEffect
    // below — load() suspends and does its IO off the main thread.
    val pipelineScope = rememberCoroutineScope()
    val pipeline = remember(engine) { GenerationPipeline(engine, pipelineScope) }
    val pipelineState by pipeline.state.collectAsState()

    LaunchedEffect(modelsPresent) {
        if (modelsPresent && !engine.isReady) {
            engine.load()
        }
    }

    // Synchronous scene holder (see SceneHolder doc): every touch /
    // button edit reads and writes this, so incremental deltas always
    // accumulate, even between recompositions.
    val sceneHolder = remember { SceneHolder(initialScene) }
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

    /** Set the scene, updating the synchronous holder and Compose state
     *  together. Every edit path (touch, buttons, inspector) must go
     *  through here, or the holder and the UI drift apart. */
    fun applyScene(next: Scene) {
        sceneHolder.current = next
        scene = next
    }

    /** Apply a scene transform, always from the freshest scene. */
    fun updateScene(transform: (Scene) -> Scene) {
        applyScene(transform(sceneHolder.current))
    }

    /** Camera pan / zoom / twist from a two-finger gesture (px deltas).
     *  Pan: the scene follows the fingers. Twist rotates the CAMERA
     *  angle, never a box. Pinch zooms by changing camera distance
     *  (distance / scale, clamped 9–55). Shared by the 3D view's
     *  handleTouch and the left preview pane's transform gestures. */
    fun applyCameraDelta(panDx: Float, panDy: Float, zoomScale: Float, rotationDeg: Float) {
        val c = sceneHolder.current.camera
        val worldPerPx = c.distance * 0.0016f
        val right = SceneCamera.groundRight(c)
        val toward = SceneCamera.groundTowardCamera(c)
        val newTarget = Vec3(
            c.target.x - right.x * panDx * worldPerPx + toward.x * panDy * worldPerPx,
            c.target.y,
            c.target.z - right.z * panDx * worldPerPx + toward.z * panDy * worldPerPx,
        )
        applyScene(sceneHolder.current.copy(camera = c.copy(
            target = newTarget,
            azimuthDeg = c.azimuthDeg + rotationDeg,
            distance = (c.distance / zoomScale).coerceIn(9f, 55f),
        )))
    }

    /** Zoom the camera by a fixed factor (on-screen fallback buttons):
     *  factor < 1 zooms in (closer), > 1 zooms out. */
    fun zoomCamera(factor: Float) {
        val c = sceneHolder.current.camera
        applyScene(sceneHolder.current.copy(camera = c.copy(
            distance = (c.distance * factor).coerceIn(9f, 55f),
        )))
    }

    /** Pan the camera target (on-screen fallback buttons). The units are
     *  *target* deltas: positive `rightUnits` moves the content left
     *  (same as dragging left), positive `towardUnits` moves it down. */
    fun panTargetBy(rightUnits: Float, towardUnits: Float) {
        val c = sceneHolder.current.camera
        val right = SceneCamera.groundRight(c)
        val toward = SceneCamera.groundTowardCamera(c)
        applyScene(sceneHolder.current.copy(camera = c.copy(
            target = Vec3(
                c.target.x + right.x * rightUnits + toward.x * towardUnits,
                c.target.y,
                c.target.z + right.z * rightUnits + toward.z * towardUnits,
            ),
        )))
    }

    /** Raw MotionEvent -> GestureHandler policy -> scene/camera edits.
     *  Returns true (consumed) for every event so SceneView's built-in
     *  detectors never also orbit/pan the camera. */
    fun handleTouch(event: MotionEvent, hitResult: io.github.sceneview.collision.HitResult?): Boolean {
        val cam = sceneHolder.current.camera
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val hitId = hitResult?.nodeOrNull?.name
                gestureHandler.onPointerDown(1, hitId)
                touch.activeBoxId = hitId
                touch.lastX = event.getX(0)
                touch.lastY = event.getY(0)
                touch.dragSnapshot = sceneHolder.current
                touch.twoFinger = false
                touch.moved = false
                if (hitId != null) selectedId = hitId
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                gestureHandler.onPointerDown(2, null)
                // A second finger cancels any box slide already made:
                // restore the pre-drag scene, as the web app does.
                if (gestureHandler.boxDragWasUndone()) {
                    touch.dragSnapshot?.let { applyScene(it) }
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
                    val panDx = cx - touch.centroidX
                    val panDy = cy - touch.centroidY
                    // Twist: rotate the CAMERA angle, never a box.
                    var dAngle = angle - touch.lastAngleDeg
                    if (dAngle > 180f) dAngle -= 360f
                    if (dAngle < -180f) dAngle += 360f
                    // Pinch: zoom by changing camera distance.
                    val scale = if (touch.lastDist > 0f) dist / touch.lastDist else 1f
                    applyCameraDelta(panDx, panDy, scale, dAngle)
                    touch.moved = true
                    touch.centroidX = cx; touch.centroidY = cy
                    touch.lastAngleDeg = angle; touch.lastDist = dist
                } else if (gestureHandler.currentMode() == PointerMode.ONE_FINGER_BOX) {
                    val boxId = touch.activeBoxId ?: return true
                    val dx = event.getX(0) - touch.lastX
                    val dy = event.getY(0) - touch.lastY
                    touch.lastX = event.getX(0)
                    touch.lastY = event.getY(0)
                    if (dx == 0f && dy == 0f) return true
                    touch.moved = true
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
                    if (dx == 0f && dy == 0f) return true
                    touch.moved = true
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
                val wasOrbit = gestureHandler.currentMode() == PointerMode.ONE_FINGER_ORBIT
                val wasCameraGesture = touch.twoFinger
                val boxId = touch.activeBoxId
                val moved = touch.moved
                val remaining = if (event.actionMasked == MotionEvent.ACTION_CANCEL) 0
                    else event.pointerCount - 1
                gestureHandler.onPointerUp(remaining)
                touch.twoFinger = false
                touch.activeBoxId = null
                touch.moved = false
                // A rider moved on its own may have left / joined an island.
                if (wasBoxDrag && boxId != null) {
                    updateScene { SceneEdit.reparentRider(it, boxId) }
                }
                // Generation restarts only if the gesture actually moved
                // something (a tap selects, it does not re-generate):
                // a box drag restarts at rough, a camera move restarts
                // rough too (new viewpoint -> new hint image).
                if (moved && engine.isReady) {
                    if (wasBoxDrag) {
                        pipeline.onSceneChanged(sceneHolder.current)
                    } else if (wasCameraGesture || wasOrbit) {
                        pipeline.onCameraChanged(sceneHolder.current)
                    }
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
            } else if (pipelineState.stage == com.chao.scenbox.ai.GenerationStage.ERROR) {
                "Generation failed: ${pipelineState.error ?: engine.statusMessage}"
            } else {
                "NPU ready — ${pipelineState.stage} ${pipelineState.stageLabel}" +
                    if (pipelineState.totalSteps > 0) {
                        " ${pipelineState.step}/${pipelineState.totalSteps}"
                    } else {
                        ""
                    }
            },
            modifier = Modifier.fillMaxWidth().padding(8.dp),
        )
        Row(modifier = Modifier.weight(1f)) {
            // LEFT: preview pane (flat text preview until generation lands)
            Column(modifier = Modifier.weight(0.42f).padding(8.dp)) {
                // The preview text block is itself touchable: drag pans,
                // pinch zooms, twist rotates the SAME shared camera as the
                // 3D view — for fingers that land on the left instead of
                // the 3D view (pinching here did nothing before).
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .pointerInput(Unit) {
                            // detectTransformGestures has NO onGestureEnd
                            // parameter in Compose 1.7 (BOM 2024.09.00) —
                            // passing one was run #8's only compile error.
                            // So track the gesture explicitly: apply
                            // pan/zoom/rotation deltas per event, and
                            // notify the pipeline ONCE, when all fingers
                            // lift (mirrors handleTouch's ACTION_UP path:
                            // a tap does not re-generate, a real move
                            // restarts at rough with the new viewpoint).
                            awaitEachGesture {
                                awaitFirstDown(requireUnconsumed = false)
                                var moved = false
                                do {
                                    val event = awaitPointerEvent()
                                    val pan = event.calculatePan()
                                    val zoom = event.calculateZoom()
                                    val rotation = event.calculateRotation()
                                    if (pan != Offset.Zero || zoom != 1f || rotation != 0f) {
                                        moved = true
                                        applyCameraDelta(pan.x, pan.y, zoom, rotation)
                                    }
                                    event.changes.forEach { it.consume() }
                                } while (event.changes.any { it.pressed })
                                if (moved && engine.isReady) {
                                    pipeline.onCameraChanged(sceneHolder.current)
                                }
                            }
                        },
                ) {
                    Column {
                        Text("Preview — ${scene.name} (camera synced with editor)")
                        Text("Zoom: $zoom — visible boxes: ${visible.size}")
                        Text(
                            "Camera: az ${"%.0f".format(scene.camera.azimuthDeg)}° " +
                                "el ${"%.0f".format(scene.camera.elevationDeg)}° " +
                                "dist ${"%.0f".format(scene.camera.distance)} — FOV ${"%.0f".format(scene.camera.fovDeg)}°",
                        )
                        if (pipelineState.preview != null) {
                            Image(
                                bitmap = pipelineState.preview!!.asImageBitmap(),
                                contentDescription = "AI-painted preview",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .aspectRatio(1f)
                                    .padding(top = 4.dp),
                            )
                            Text(
                                "AI preview — ${pipelineState.stage} · ${pipelineState.stageLabel}" +
                                    if (pipelineState.totalSteps > 0) {
                                        " · step ${pipelineState.step}/${pipelineState.totalSteps}"
                                    } else {
                                        ""
                                    },
                            )
                        } else {
                            Text("Sun: ${"%.0f".format(scene.camera.sunAzimuthDeg)}° — preview is untextured until AI generation lands")
                        }
                        Text("Drag here: pan · pinch: zoom · twist: rotate camera")
                    }
                }
                // Generation controls: rough first, detail on demand.
                // Moving a box restarts at rough automatically.
                Row(modifier = Modifier.padding(top = 8.dp)) {
                    Button(
                        onClick = { pipeline.generate(sceneHolder.current) },
                        enabled = modelsPresent && engine.isReady && !pipeline.isGenerating,
                    ) { Text("Generate") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(
                        onClick = { pipeline.stopRefining() },
                        enabled = pipeline.isGenerating,
                    ) { Text("Stop") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(
                        onClick = { pipeline.requestFullDetail(sceneHolder.current) },
                        enabled = modelsPresent && engine.isReady && !pipeline.isGenerating,
                    ) { Text("Full detail") }
                }
                if (pipelineState.stage == com.chao.scenbox.ai.GenerationStage.ERROR) {
                    Text(
                        "Generation failed: ${pipelineState.error ?: "unknown error"}",
                        modifier = Modifier.padding(top = 4.dp),
                    )
                }
                Row(modifier = Modifier.padding(top = 8.dp)) {
                    Button(onClick = { zoom = DetailLevel.FAR }) { Text("Far") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = { zoom = DetailLevel.MID }) { Text("Mid") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = { zoom = DetailLevel.CLOSE }) { Text("Close") }
                }
                // On-screen camera fallback: Zoom in/out and Pan buttons,
                // so zoom/pan work even if a pinch/pan gesture is ever
                // swallowed again.
                Row(modifier = Modifier.padding(top = 8.dp)) {
                    Button(onClick = {
                        zoomCamera(0.8f)
                        if (engine.isReady) pipeline.onCameraChanged(sceneHolder.current)
                    }) { Text("Zoom in") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = {
                        zoomCamera(1.25f)
                        if (engine.isReady) pipeline.onCameraChanged(sceneHolder.current)
                    }) { Text("Zoom out") }
                }
                Row(modifier = Modifier.padding(top = 4.dp)) {
                    Button(onClick = {
                        panTargetBy(2f, 0f)
                        if (engine.isReady) pipeline.onCameraChanged(sceneHolder.current)
                    }) { Text("←") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = {
                        panTargetBy(-2f, 0f)
                        if (engine.isReady) pipeline.onCameraChanged(sceneHolder.current)
                    }) { Text("→") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = {
                        panTargetBy(0f, -2f)
                        if (engine.isReady) pipeline.onCameraChanged(sceneHolder.current)
                    }) { Text("↑") }
                    Spacer(modifier = Modifier.width(4.dp))
                    Button(onClick = {
                        panTargetBy(0f, 2f)
                        if (engine.isReady) pipeline.onCameraChanged(sceneHolder.current)
                    }) { Text("↓") }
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
                        // Read through the synchronous holder so the camera
                        // follows touch edits immediately, not on the next
                        // recomposition.
                        val cam = sceneHolder.current.camera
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
                    onSceneChange = { newScene -> applyScene(newScene) },
                    // A slider release is a scene edit: cancel refining,
                    // restart at rough (only once per release, not per tick).
                    onEditFinished = {
                        if (engine.isReady) pipeline.onSceneChanged(sceneHolder.current)
                    },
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
    onEditFinished: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(250.dp)
            .verticalScroll(rememberScrollState())
            .padding(top = 8.dp),
    ) {
        Text("1 finger on a box: move · empty space: orbit · 2 fingers: pan + twist camera · pinch: zoom · Left preview: drag pans, pinch zooms · Zoom/Pan buttons on the left")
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
        LabeledSlider("X", selected.position.x, -20f..20f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setPosition(scene, selected.id, selected.position.copy(x = v)))
        }
        LabeledSlider("Y (lift)", selected.position.y, -6f..15f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setPosition(scene, selected.id, selected.position.copy(y = v)))
        }
        LabeledSlider("Z", selected.position.z, -15f..15f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setPosition(scene, selected.id, selected.position.copy(z = v)))
        }
        LabeledSlider("Width", selected.size.x, 0.3f..45f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setSize(scene, selected.id, selected.size.copy(x = v)))
        }
        LabeledSlider("Height", selected.size.y, 0.3f..45f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setSize(scene, selected.id, selected.size.copy(y = v)))
        }
        LabeledSlider("Depth", selected.size.z, 0.3f..45f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setSize(scene, selected.id, selected.size.copy(z = v)))
        }
        LabeledSlider("Yaw", selected.rotation.yaw, -180f..180f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setRotation(scene, selected.id, selected.rotation.copy(yaw = v)))
        }
        LabeledSlider("Pitch", selected.rotation.pitch, -90f..90f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setRotation(scene, selected.id, selected.rotation.copy(pitch = v)))
        }
        LabeledSlider("Roll", selected.rotation.roll, -90f..90f, onEditFinished) { v ->
            onSceneChange(SceneEdit.setRotation(scene, selected.id, selected.rotation.copy(roll = v)))
        }
    }
}

@Composable
private fun LabeledSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onFinished: (() -> Unit)? = null,
    onChange: (Float) -> Unit,
) {
    Row(modifier = Modifier.fillMaxWidth()) {
        Text("$label ${"%.1f".format(value)}", modifier = Modifier.width(110.dp))
        Slider(
            value = value,
            onValueChange = onChange,
            onValueChangeFinished = onFinished,
            valueRange = range,
            modifier = Modifier.weight(1f),
        )
    }
}
