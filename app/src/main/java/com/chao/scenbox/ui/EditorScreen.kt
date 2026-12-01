package com.chao.scenbox.ui

import android.net.Uri
import android.view.MotionEvent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.BoxWithConstraints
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.GenerationPipeline
import com.chao.scenbox.ai.ModelImporter
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.QnnDiffusionEngine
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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Split screen on wide screens (Pad landscape), mirroring the web
 * prototype:
 *   LEFT  — preview (AI-painted image when ready; flat 3D render until then)
 *   RIGHT — 3D box editor (SceneView / Filament, synced camera)
 *
 * Both panes share ONE CameraState (see scene/SceneModel.kt): the left
 * preview and the right 3D editor use one camera — same position, angle,
 * distance, target and 44° FOV. There is no separate "preview camera".
 *
 * On narrow screens (phone portrait, width < 600dp) the panes stack
 * vertically instead — preview on top, 3D editor next (fixed 320dp
 * height), inspector and boxes list below — and the WHOLE screen
 * scrolls vertically, so nothing is cut off at the bottom.
 *
 * A landscape phone is WIDE but SHORT (height ~360dp): width alone
 * would pick the side-by-side layout, and then the left pane's
 * content (preview + Generate + Far/Mid/Close + Zoom + Pan + boxes
 * list) is taller than the screen, with the Pan buttons and the list
 * below the fold and unreachable — the right inspector scrolls on
 * its own, but the page does not. So the layout is decided on width
 * OR height: stack vertically when width < 600dp OR height < 550dp.
 * And in the wide layout the LEFT pane now scrolls on its own too
 * (its boxes list is a plain Column inside that scroll, NOT a nested
 * LazyColumn — a LazyColumn inside a scrolling Column gets no
 * bounded height and its items become unreachable).
 *
 * GESTURE ZONES — this is deliberate, do not re-add a handler outside
 * the 3D pane:
 * - ONLY the 3D SceneView pane captures gestures: 1-finger box-move /
 *   orbit, 2-finger pan / twist camera / pinch zoom.
 * - Everything outside it is normal app UI: tap, scroll, slide, with
 *   NO camera side-effects. The left preview pane used to have its
 *   own detectTransformGestures handler (added in the pinch fix); it
 *   swallowed the vertical drags that should scroll the boxes list,
 *   so on a phone the left side could not be scrolled down at all
 *   while the right side (inspector) scrolled fine. That handler is
 *   GONE. Camera control outside the 3D pane is via the labelled
 *   Zoom in / Zoom out and Pan buttons only.
 * - There is no parent-level pointerInput / touch handler anywhere in
 *   this screen — gestures cannot leak across panes.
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
 *
 * Generation wired (QNN engine step — NOT tested on device yet):
 * - Generation stage badge + Generate / Stop / Full detail buttons
 *   in the preview pane, driven by GenerationPipeline's StateFlow.
 * - Preview pane shows the AI preview bitmap when the pipeline emits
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
    // The engine can CHANGE after launch: MainActivity passes a stub
    // when no models are installed, and a successful in-app import
    // (below) swaps it for the real QNN engine. Everything in this
    // screen reads activeEngine, never the original `engine` param.
    var activeEngine by remember { mutableStateOf(engine) }
    var modelsPresentState by remember { mutableStateOf(modelsPresent) }
    val pipeline = remember(activeEngine) { GenerationPipeline(activeEngine, pipelineScope) }
    val pipelineState by pipeline.state.collectAsState()

    LaunchedEffect(modelsPresentState, activeEngine) {
        if (modelsPresentState && !activeEngine.isReady) {
            activeEngine.load()
        }
    }

    // --- In-app model import (2026-12-01) ---
    // The Files app will not show Android/data, so Chao cannot move
    // the unzipped model folders there by hand. This button opens the
    // system folder picker (SAF) instead; ModelImporter copies the
    // picked folder into the app's files/models/<bundle>/ dir.
    // Tap once per bundle: pick stable_diffusion_v1_5, then tap again
    // and pick controlnet_canny. Picking a parent folder containing
    // both also works and imports both in one go.
    val context = LocalContext.current
    var importing by remember { mutableStateOf(false) }
    var importStatus by remember { mutableStateOf<String?>(null) }
    val pickLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri: Uri? ->
        if (uri == null) {
            importStatus = "Import cancelled — tap Import models to try again."
            return@rememberLauncherForActivityResult
        }
        importing = true
        importStatus = "Importing… copying files — the big .bin files take a while, leave the app open."
        pipelineScope.launch {
            try {
                val results = withContext(Dispatchers.IO) {
                    ModelImporter.importTree(context, uri)
                }
                val totalFiles = results.sumOf { it.filesCopied }
                val totalMb = results.sumOf { it.bytesCopied } / 1_048_576
                val allOk = ModelManager.allPresent(context)
                val imported = results.joinToString { "${it.bundleId} (${it.filesCopied} files)" }
                importStatus = if (allOk) {
                    "Imported $imported ($totalMb MB). All models present — Generate is ready."
                } else {
                    "Imported $imported ($totalMb MB). ${ModelImporter.missingSummary(context)} Tap Import models again and pick the other folder."
                }
                if (allOk) {
                    modelsPresentState = true
                    if (activeEngine !is QnnDiffusionEngine) {
                        activeEngine = QnnDiffusionEngine(context.applicationContext)
                    }
                }
            } catch (e: Exception) {
                importStatus = "Import failed: ${e.message ?: e.javaClass.simpleName}"
            } finally {
                importing = false
            }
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
     *  (distance / scale, clamped 9–55). Used ONLY by the 3D view's
     *  handleTouch — nothing outside the 3D pane may call this with
     *  gesture deltas (see GESTURE ZONES above). */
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

    /** Notify the pipeline that the camera moved (button press only —
     *  gestures notify from handleTouch's ACTION_UP path). */
    fun notifyCameraChanged() {
        if (activeEngine.isReady) pipeline.onCameraChanged(sceneHolder.current)
    }

    /** Raw MotionEvent -> GestureHandler policy -> scene/camera edits.
     *  Returns true (consumed) for every event so SceneView's built-in
     *  detectors never also orbit/pan the camera. This is the ONLY
     *  gesture handler on the screen — it is attached to the SceneView
     *  alone, so fingers outside the 3D pane never reach it. */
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
                if (moved && activeEngine.isReady) {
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

    // The 3D editor content (SceneView + Inspector), used in both
    // layouts — only its size / scrolling differs.
    @Composable
    fun EditorContent(sceneViewModifier: Modifier, inspectorScrollable: Boolean) {
        SceneView(
            modifier = sceneViewModifier,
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
                if (activeEngine.isReady) pipeline.onSceneChanged(sceneHolder.current)
            },
            scrollable = inspectorScrollable,
        )
    }

    Column(modifier = Modifier.fillMaxSize()) {
        // Status bar — honest about what works.
        Text(
            text = if (!modelsPresentState) {
                "AI models not installed — editor works, generation disabled. See README > Models."
            } else if (!activeEngine.isReady) {
                "Models found — ${activeEngine.statusMessage}"
            } else if (pipelineState.stage == com.chao.scenbox.ai.GenerationStage.ERROR) {
                "Generation failed: ${pipelineState.error ?: activeEngine.statusMessage}"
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
        BoxWithConstraints(modifier = Modifier.weight(1f)) {
            // Stack vertically when the screen is narrow OR short:
            // a landscape phone is wide (> 600dp) but only ~360dp
            // tall, and the side-by-side layout cannot fit its left
            // pane in that height. The Pad (landscape, tall) stays
            // side-by-side.
            val narrow = maxWidth < 600.dp || maxHeight < 550.dp
            if (narrow) {
                // PHONE PORTRAIT: stack vertically, whole screen
                // scrolls. Preview on top, 3D editor next (fixed
                // 320dp — a usable pane, not a strip), inspector and
                // boxes list below. No gesture handler anywhere
                // outside the 3D pane, so dragging here scrolls the
                // page instead of moving the camera.
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(8.dp),
                ) {
                    PreviewPane(
                        scene = scene,
                        zoom = zoom,
                        visibleCount = visible.size,
                        pipelineState = pipelineState,
                        modelsPresent = modelsPresentState,
                        engine = activeEngine,
                        pipeline = pipeline,
                        currentScene = { sceneHolder.current },
                        onZoomChange = { zoom = it },
                        zoomCamera = ::zoomCamera,
                        panTargetBy = ::panTargetBy,
                        onCameraChanged = ::notifyCameraChanged,
                        importStatus = importStatus,
                        importing = importing,
                        onImportModels = { pickLauncher.launch(null) },
                    )
                    Text(
                        "3D editor — drag a box to move it · drag empty space to orbit · 2 fingers: pan + twist + pinch zoom",
                        modifier = Modifier.padding(top = 12.dp, bottom = 4.dp),
                    )
                    EditorContent(
                        sceneViewModifier = Modifier
                            .fillMaxWidth()
                            .height(320.dp),
                        inspectorScrollable = false,
                    )
                    BoxesList(
                        visible = visible,
                        selectedId = selectedId,
                        onSelect = { selectedId = it },
                        scrollable = false,
                    )
                }
            } else {
                // PAD LANDSCAPE: the original side-by-side split.
                Row(modifier = Modifier.fillMaxSize()) {
                    // LEFT: preview pane — plain text / buttons / list.
                    // NO touch handler here: a vertical drag on the
                    // left scrolls the boxes list, it does not pan
                    // the camera (that was the phone bug). The left
                    // pane scrolls on its OWN (verticalScroll), so
                    // on a short screen the Pan buttons and the boxes
                    // list below them are reachable by scrolling the
                    // left pane — the whole page cannot scroll here
                    // because the right pane's 3D view needs a fixed
                    // height. The boxes list is a plain Column inside
                    // that scroll, not a nested LazyColumn.
                    Column(
                        modifier = Modifier
                            .weight(0.42f)
                            .verticalScroll(rememberScrollState())
                            .padding(8.dp),
                    ) {
                        PreviewPane(
                            scene = scene,
                            zoom = zoom,
                            visibleCount = visible.size,
                            pipelineState = pipelineState,
                            modelsPresent = modelsPresentState,
                            engine = activeEngine,
                            pipeline = pipeline,
                            currentScene = { sceneHolder.current },
                            onZoomChange = { zoom = it },
                            zoomCamera = ::zoomCamera,
                            panTargetBy = ::panTargetBy,
                            onCameraChanged = ::notifyCameraChanged,
                            importStatus = importStatus,
                            importing = importing,
                            onImportModels = { pickLauncher.launch(null) },
                        )
                        BoxesList(
                            visible = visible,
                            selectedId = selectedId,
                            onSelect = { selectedId = it },
                            scrollable = false,
                        )
                    }

                    // RIGHT: 3D box editor + inspector. The ONLY
                    // gesture zone on the screen.
                    Column(modifier = Modifier.weight(0.58f).padding(8.dp)) {
                        EditorContent(
                            sceneViewModifier = Modifier
                                .fillMaxWidth()
                                .weight(1f),
                            inspectorScrollable = true,
                        )
                    }
                }
            }
        }
    }
}

/**
 * Preview pane: status text, AI preview bitmap when there is one,
 * generation controls, Far / Mid / Close, and the labelled Zoom in /
 * out and Pan buttons.
 *
 * Plain UI only — NO pointerInput / gesture handler here. Dragging on
 * this pane scrolls the page / list; it must never pan or zoom the
 * camera. Camera control from outside the 3D pane is buttons only.
 * The buttons are full-width (weight) with real text labels — on a
 * narrow phone the old squeezed row rendered them as blank purple
 * pills with no readable label.
 */
@Composable
private fun PreviewPane(
    scene: Scene,
    zoom: DetailLevel,
    visibleCount: Int,
    pipelineState: GenerationPipeline.PipelineUiState,
    modelsPresent: Boolean,
    engine: DiffusionEngine,
    pipeline: GenerationPipeline,
    currentScene: () -> Scene,
    onZoomChange: (DetailLevel) -> Unit,
    zoomCamera: (Float) -> Unit,
    panTargetBy: (Float, Float) -> Unit,
    onCameraChanged: () -> Unit,
    importStatus: String? = null,
    importing: Boolean = false,
    onImportModels: () -> Unit = {},
) {
    Column {
        Text("Preview — ${scene.name} (camera synced with editor)")
        Text("Zoom: $zoom — visible boxes: $visibleCount")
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
        // Generation controls: rough first, detail on demand.
        // Moving a box restarts at rough automatically.
        // "Import models" is shown while models are missing: it opens
        // the system folder picker so Chao can pick the unzipped
        // model folder(s) from Downloads — the Files app will not
        // show Android/data, so the app copies them itself.
        Row(modifier = Modifier.padding(top = 8.dp)) {
            Button(
                onClick = { pipeline.generate(currentScene()) },
                enabled = modelsPresent && engine.isReady && !pipeline.isGenerating,
            ) { Text("Generate") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = { pipeline.stopRefining() },
                enabled = pipeline.isGenerating,
            ) { Text("Stop") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = { pipeline.requestFullDetail(currentScene()) },
                enabled = modelsPresent && engine.isReady && !pipeline.isGenerating,
            ) { Text("Full detail") }
        }
        if (!modelsPresent) {
            Row(modifier = Modifier.padding(top = 8.dp)) {
                Button(
                    onClick = onImportModels,
                    enabled = !importing,
                ) { Text(if (importing) "Importing…" else "Import models") }
            }
            Text(
                "Pick the unzipped stable_diffusion_v1_5 folder in Downloads, " +
                    "then tap Import models again and pick controlnet_canny. " +
                    "Or pick a folder containing both.",
                modifier = Modifier.padding(top = 4.dp),
            )
        }
        if (importStatus != null) {
            Text(importStatus!!, modifier = Modifier.padding(top = 4.dp))
        }
        if (pipelineState.stage == com.chao.scenbox.ai.GenerationStage.ERROR) {
            Text(
                "Generation failed: ${pipelineState.error ?: "unknown error"}",
                modifier = Modifier.padding(top = 4.dp),
            )
        }
        Row(modifier = Modifier.padding(top = 8.dp)) {
            Button(
                onClick = { onZoomChange(DetailLevel.FAR) },
                modifier = Modifier.weight(1f),
            ) { Text("Far") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = { onZoomChange(DetailLevel.MID) },
                modifier = Modifier.weight(1f),
            ) { Text("Mid") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = { onZoomChange(DetailLevel.CLOSE) },
                modifier = Modifier.weight(1f),
            ) { Text("Close") }
        }
        // On-screen camera fallback: Zoom in/out and Pan buttons,
        // so zoom/pan work even if a pinch/pan gesture is ever
        // swallowed again. Labelled with words — never bare arrows
        // or blank pills.
        Row(modifier = Modifier.padding(top = 8.dp)) {
            Button(
                onClick = {
                    zoomCamera(0.8f)
                    onCameraChanged()
                },
                modifier = Modifier.weight(1f),
            ) { Text("Zoom in") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = {
                    zoomCamera(1.25f)
                    onCameraChanged()
                },
                modifier = Modifier.weight(1f),
            ) { Text("Zoom out") }
        }
        Text("Pan:", modifier = Modifier.padding(top = 8.dp))
        Row(modifier = Modifier.padding(top = 4.dp)) {
            Button(
                onClick = {
                    panTargetBy(2f, 0f)
                    onCameraChanged()
                },
                modifier = Modifier.weight(1f),
            ) { Text("Left") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = {
                    panTargetBy(-2f, 0f)
                    onCameraChanged()
                },
                modifier = Modifier.weight(1f),
            ) { Text("Right") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = {
                    panTargetBy(0f, -2f)
                    onCameraChanged()
                },
                modifier = Modifier.weight(1f),
            ) { Text("Up") }
            Spacer(modifier = Modifier.width(4.dp))
            Button(
                onClick = {
                    panTargetBy(0f, 2f)
                    onCameraChanged()
                },
                modifier = Modifier.weight(1f),
            ) { Text("Down") }
        }
    }
}

/** Boxes list, tap to select.
 *  `scrollable = true` is kept only for a LazyColumn used on its own
 *  inside a fixed-height pane. Both layouts now use `false`: a plain
 *  Column inside a scrolling parent (the whole page in the narrow
 *  layout, the left pane's own verticalScroll in the wide layout) —
 *  a LazyColumn inside a scrolling Column gets no bounded height, so
 *  its bottom items become unreachable, which was the landscape-phone
 *  bug (Pan buttons + list below the fold, page not scrolling). */
@Composable
private fun BoxesList(
    visible: List<SceneObject>,
    selectedId: String?,
    onSelect: (String) -> Unit,
    scrollable: Boolean,
    modifier: Modifier = Modifier,
) {
    Text("Boxes (tap to select):", modifier = Modifier.padding(top = 8.dp))
    if (scrollable) {
        LazyColumn(modifier = modifier) {
            items(visible, key = { it.id }) { obj ->
                Text(
                    text = (if (obj.id == selectedId) "▸ " else "") +
                        "${obj.name} (${obj.kind.name.lowercase()})",
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelect(obj.id) }
                        .padding(vertical = 4.dp),
                )
            }
        }
    } else {
        Column(modifier = modifier) {
            visible.forEach { obj ->
                Text(
                    text = (if (obj.id == selectedId) "▸ " else "") +
                        "${obj.name} (${obj.kind.name.lowercase()})",
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { onSelect(obj.id) }
                        .padding(vertical = 4.dp),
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
 *  [SceneEdit] so riders follow their island (full rigid transform).
 *
 *  `scrollable = true` (wide layout): fixed 250dp height with its own
 *  vertical scroll, as before. `false` (narrow layout): no fixed
 *  height and no inner scroll — the whole page scrolls instead, so a
 *  nested scroll container cannot trap the drag. */
@Composable
private fun Inspector(
    selected: SceneObject?,
    scene: Scene,
    onSceneChange: (Scene) -> Unit,
    onEditFinished: () -> Unit,
    scrollable: Boolean = true,
) {
    val columnModifier = if (scrollable) {
        Modifier
            .fillMaxWidth()
            .height(250.dp)
            .verticalScroll(rememberScrollState())
            .padding(top = 8.dp)
    } else {
        Modifier
            .fillMaxWidth()
            .padding(top = 8.dp)
    }
    Column(modifier = columnModifier) {
        Text("In the 3D view: 1 finger on a box: move · empty space: orbit · 2 fingers: pan + twist camera · pinch: zoom")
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
        // Narrow label column so the slider itself fits on a phone
        // width — the old 110dp label pushed the slider track off
        // the right edge in the narrow right pane.
        Text("$label ${"%.1f".format(value)}", modifier = Modifier.width(88.dp))
        Slider(
            value = value,
            onValueChange = onChange,
            onValueChangeFinished = onFinished,
            valueRange = range,
            modifier = Modifier.weight(1f),
        )
    }
}
