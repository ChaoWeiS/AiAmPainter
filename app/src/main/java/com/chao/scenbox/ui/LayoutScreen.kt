@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package com.chao.scenbox.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Image as ImageIcon
import androidx.compose.material.icons.outlined.Save
import androidx.compose.ui.unit.IntOffset
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.chao.scenbox.ai.StubDiffusionEngine
import com.chao.scenbox.project.Projects
import android.os.SystemClock
import androidx.compose.material.icons.outlined.Casino
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.HighQuality
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.TextButton
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.GenerationPipeline
import com.chao.scenbox.ai.GenerationStage
import com.chao.scenbox.ai.ModelImporter
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.QnnDiffusionEngine
import com.chao.scenbox.ai.SdxsEngine
import com.chao.scenbox.layout.Layout
import com.chao.scenbox.layout.LayoutPrompt
import com.chao.scenbox.layout.LayoutRenderer
import com.chao.scenbox.layout.Shape
import com.chao.scenbox.scene.Vec3
import com.chao.scenbox.sketch.PenGesture
import com.chao.scenbox.sketch.PenInput
import com.chao.scenbox.sketch.SketchStyle
import com.chao.scenbox.sketch.VoiceLabeler
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.sqrt

/**
 * 3D layout mode (2026-12-10): Chao's "boxes and cones with names, seen
 * through a camera" idea.
 *
 *   LEFT   — the AI's picture. While you drag, the one-step SDXS live
 *            preview repaints every frame (~16 fps lab figure); when you
 *            stop for a moment, the 20-step painter makes the full
 *            painting (if its models are installed).
 *   MIDDLE — the 3D view. Drag a shape to move it on the ground, drag
 *            empty space to orbit, two fingers to zoom / pan.
 *   RIGHT  — add shapes; for the selected one: its name (type or mic),
 *            hard / soft, size, lift, turn, tilt.
 */
@Composable
fun LayoutScreen(
    engine: DiffusionEngine,
    modelsPresent: Boolean,
    sdxs: SdxsEngine,
    personas: @Composable RowScope.() -> Unit = {},
    help: @Composable RowScope.() -> Unit = {},
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var layout by remember { mutableStateOf(Layout.starterTemple()) }
    var version by remember { mutableStateOf(0) }
    var selectedId by remember { mutableStateOf<Int?>(null) }
    var controlScale by remember { mutableStateOf(1f) }
    var seed by remember { mutableStateOf(7L) }
    var showAiView by remember { mutableStateOf(false) }
    var autoFull by remember { mutableStateOf(true) }

    fun edit(f: (Layout) -> Layout) {
        layout = f(layout)
        version++
    }

    // --- Live preview (SDXS) ---------------------------------------------
    var sdxsPresent by remember { mutableStateOf(ModelManager.sdxsPresent(context)) }
    var sdxsReload by remember { mutableStateOf(0) }
    LaunchedEffect(sdxsPresent, sdxsReload) { if (sdxsPresent && !sdxs.isReady) sdxs.load() }
    var liveImage by remember { mutableStateOf<Bitmap?>(null) }
    var liveError by remember { mutableStateOf<String?>(null) }
    val currentLayout by rememberUpdatedState(layout)
    val currentVersion by rememberUpdatedState(version)
    val currentScale by rememberUpdatedState(controlScale)
    val currentSeed by rememberUpdatedState(seed)
    LaunchedEffect(sdxs.isReady) {
        if (!sdxs.isReady) return@LaunchedEffect
        var painted = -1
        while (true) {
            val v = currentVersion
            if (v != painted) {
                val l = currentLayout
                try {
                    val img = withContext(Dispatchers.Default) {
                        sdxs.paint(LayoutPrompt.build(l), LayoutRenderer.renderControl(l), currentScale, currentSeed)
                    }
                    liveImage = img
                    liveError = null
                    painted = v
                } catch (e: Exception) {
                    if (e is kotlinx.coroutines.CancellationException) throw e
                    liveError = e.message ?: e.javaClass.simpleName
                    painted = v
                    delay(1000)
                }
            } else {
                delay(15)
            }
        }
    }

    // --- Full painting (20-step painter) when you stop for a moment ------
    var activeEngine by remember { mutableStateOf(engine) }
    var modelsPresentState by remember { mutableStateOf(modelsPresent) }
    val pipeline = remember(activeEngine) { GenerationPipeline(activeEngine, scope) }
    val pipelineState by pipeline.state.collectAsState()
    LaunchedEffect(modelsPresentState, activeEngine) {
        if (modelsPresentState && !activeEngine.isReady) activeEngine.load()
    }
    val engineReady = activeEngine.isReady
    var fullVersion by remember { mutableStateOf(-1) }
    var fullFresh by remember { mutableStateOf(false) }
    LaunchedEffect(version, autoFull, engineReady) {
        if (pipeline.isGenerating) pipeline.stopRefining()
        fullFresh = false
        if (!autoFull || !engineReady) return@LaunchedEffect
        delay(FULL_AFTER_STILL_MS)
        val l = layout
        fullVersion = version
        pipeline.requestFullDetail { LayoutPrompt.fullRequest(l, LayoutRenderer.renderControl(l)) }
    }
    // The pipeline keeps its last preview until the new run's first one
    // (step 4): only show the full painting once it belongs to this layout.
    LaunchedEffect(pipelineState) {
        if (fullVersion == version && pipelineState.stage == GenerationStage.ROUGH && pipelineState.step >= 4) {
            fullFresh = true
        }
    }

    // --- Import (one folder at a time: sdxs_512, or the painter bundles) ---
    var importing by remember { mutableStateOf(false) }
    var importStatus by remember { mutableStateOf<String?>(null) }
    val pickLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        importing = true
        importStatus = "Importing… big files, leave the app open."
        scope.launch {
            try {
                val results = withContext(Dispatchers.IO) { ModelImporter.importTree(context, uri) }
                val mb = results.sumOf { it.bytesCopied } / 1_048_576
                importStatus = "Imported ${results.joinToString { it.bundleId }} ($mb MB)."
                if (ModelManager.sdxsPresent(context)) sdxsPresent = true
                if (ModelManager.allPresent(context)) {
                    modelsPresentState = true
                    if (activeEngine !is QnnDiffusionEngine) activeEngine = QnnDiffusionEngine(context.applicationContext)
                }
            } catch (e: Exception) {
                importStatus = "Import failed: ${e.message ?: e.javaClass.simpleName}"
            } finally {
                importing = false
            }
        }
    }

    // --- Voice names ---------------------------------------------------------
    val voice = remember { VoiceLabeler(context.applicationContext) }
    DisposableEffect(voice) { onDispose { voice.stop() } }
    var listening by remember { mutableStateOf(false) }
    var voiceStatus by remember { mutableStateOf<String?>(null) }
    // "Listen while I draw": adding a shape opens the mic for its name; it
    // closes ~5 s after you last touched the scene if nothing was said.
    var autoListening by remember { mutableStateOf(false) }
    var lastTouchAt by remember { mutableLongStateOf(0L) }
    var heardAny by remember { mutableStateOf(false) }
    fun startListening(auto: Boolean = false) {
        val id = selectedId ?: run { voiceStatus = "Select a shape first, then name it."; return }
        listening = true; autoListening = auto; heardAny = false
        voiceStatus = "Listening…"
        voice.listen(
            onPartial = { heardAny = true; voiceStatus = "“$it”" },
            onResult = { text ->
                listening = false; autoListening = false
                voiceStatus = null
                edit { it.update(id) { o -> o.copy(label = text.trim()) } }
            },
            onError = { msg ->
                listening = false
                if (autoListening && SystemClock.uptimeMillis() - lastTouchAt < AUTO_LISTEN_GRACE_MS) startListening(auto = true)
                else { val wasAuto = autoListening; autoListening = false; voiceStatus = if (wasAuto) null else msg }
            },
        )
    }
    LaunchedEffect(listening, autoListening) {
        while (listening && autoListening) {
            delay(400)
            if (!heardAny && SystemClock.uptimeMillis() - lastTouchAt > AUTO_LISTEN_GRACE_MS) {
                voice.stop(); listening = false; autoListening = false; voiceStatus = null
            }
        }
    }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startListening(auto = false) else voiceStatus = "Microphone permission denied — type the name instead."
    }
    fun onMic() {
        if (listening) { voice.stop(); listening = false; return }
        val ok = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        if (ok) startListening(auto = false) else micPermission.launch(Manifest.permission.RECORD_AUDIO)
    }
    LaunchedEffect(Unit) {
        PenInput.gestures.collect { g ->
            when (g) {
                PenGesture.SQUEEZE -> onMic()
                PenGesture.DOUBLE_TAP, PenGesture.TOGGLE_ERASER ->
                    selectedId?.let { id -> edit { it.update(id) { o -> o.copy(soft = !o.soft) } } }
                else -> Unit
            }
        }
    }

    val controlPreview = remember(layout) { LayoutRenderer.renderControl(layout) }
    val prompt = remember(layout) { LayoutPrompt.build(layout) }

    val sel = layout.byId(selectedId)
    var dockOpen by remember { mutableStateOf(true) }
    var dockTab by remember { mutableStateOf(0) }
    var dockWidth by remember { mutableStateOf(300.dp) }
    var aiOffset by remember { mutableStateOf<IntOffset?>(null) }
    var aiSide by remember { mutableStateOf(400.dp) }
    var aiFolded by remember { mutableStateOf(false) }
    var projectName by remember { mutableStateOf<String?>(null) }
    var showSave by remember { mutableStateOf(false) }
    var showOpen by remember { mutableStateOf(false) }
    var toast by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(toast) { if (toast != null) { delay(2500); toast = null } }
    fun reloadModels() {
        ModelManager.scan(context, force = true)
        sdxs.release()
        sdxsPresent = ModelManager.sdxsPresent(context)
        sdxsReload++
        runCatching { activeEngine.release() }
        modelsPresentState = ModelManager.allPresent(context)
        activeEngine = if (modelsPresentState) QnnDiffusionEngine(context.applicationContext) else StubDiffusionEngine()
    }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
        if ((!sdxsPresent || !modelsPresentState) && ModelManager.hasAllFilesAccess()) {
            ModelManager.scan(context, force = true)
            if (ModelManager.sdxsPresent(context) != sdxsPresent || ModelManager.allPresent(context) != modelsPresentState) reloadModels()
        }
    }
    fun addShape(s: Shape) {
        val (l, id) = layout.add(s); layout = l; version++; selectedId = id; dockOpen = true; dockTab = 0
        lastTouchAt = SystemClock.uptimeMillis()
        if (AppSettings.listenWhileDrawing && !listening &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        ) startListening(auto = true)
    }

    Column(Modifier.fillMaxSize()) {
        // ===================== TOP BAR =====================
        StudioTopBar(
            personas = personas,
            context = {
                if (sel == null) {
                    Text("Tap a shape to select it · drag empty space to orbit · two fingers to zoom / pan", fontSize = 13.sp)
                } else {
                    Text(sel.shape.title, fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text(sel.label.ifBlank { "unnamed" }, fontSize = 14.sp)
                    FilterChip(!sel.soft, { edit { it.update(sel.id) { o -> o.copy(soft = false) } } }, { Text("Hard") })
                    FilterChip(sel.soft, { edit { it.update(sel.id) { o -> o.copy(soft = true) } } }, { Text("Soft") })
                    ToolIcon(Icons.Outlined.Mic, if (listening) "Stop listening" else "Say what it is (pen squeeze)", { onMic() }, selected = listening)
                    voiceStatus?.let { Text(it, fontSize = 13.sp, color = Color(0xFF7E57C2)) }
                }
            },
            end = {
                ToolIcon(Icons.Outlined.Save, "Save", { showSave = true })
                ToolIcon(Icons.Outlined.FolderOpen, "Open", { showOpen = true })
                ToolIcon(Icons.Outlined.ImageIcon, "Export the AI picture to the gallery", {
                    val img = pipelineState.preview?.takeIf { fullVersion == version } ?: liveImage
                    toast = when {
                        img == null -> "Nothing painted yet"
                        Projects.exportToGallery(context, projectName ?: Projects.defaultName(Projects.Kind.LAYOUT), img) -> "Saved to Pictures/AiAmPainter"
                        else -> "Couldn't save the picture"
                    }
                })
                ToolIcon(Icons.Outlined.Layers, if (dockOpen) "Hide panels" else "Show panels", { dockOpen = !dockOpen }, selected = dockOpen)
                help()
            },
        )
        Row(Modifier.weight(1f).fillMaxWidth()) {
            // ===================== TOOL RAIL =====================
            ToolRail {
                ToolIcon(BoxIcon, "Add box", { addShape(Shape.BOX) })
                ToolIcon(CylinderIcon, "Add cylinder", { addShape(Shape.CYLINDER) })
                ToolIcon(SphereIcon, "Add sphere", { addShape(Shape.SPHERE) })
                ToolIcon(ConeIcon, "Add cone", { addShape(Shape.CONE) })
                ToolIcon(PyramidIcon, "Add pyramid", { addShape(Shape.PYRAMID) })
                Spacer(Modifier.height(8.dp))
                ToolIcon(Icons.Outlined.ContentCopy, "Duplicate shape", {
                    sel?.let { val (l, id) = layout.duplicate(it.id); layout = l; version++; selectedId = id }
                }, enabled = sel != null)
                ToolIcon(Icons.Outlined.Delete, "Delete shape", { sel?.let { s -> edit { it.remove(s.id) }; selectedId = null } },
                    enabled = sel != null, tint = Color(0xFFC62828))
                Spacer(Modifier.height(8.dp))
                ToolIcon(Icons.Outlined.Visibility, if (showAiView) "Show the painting" else "Show what the AI sees", { showAiView = !showAiView }, selected = showAiView)
                ToolIcon(Icons.Outlined.Casino, "New variation", { seed++; version++ })
                ToolIcon(Icons.Outlined.HighQuality, "Full painting now", {
                    val l = layout
                    fullVersion = version
                    fullFresh = false
                    pipeline.requestFullDetail { LayoutPrompt.fullRequest(l, LayoutRenderer.renderControl(l)) }
                }, enabled = engineReady && !pipeline.isGenerating)
            }

            // ===================== MAIN: 3D view + AI =====================
            BoxWithConstraints(Modifier.weight(1f).fillMaxSize().background(WorkspaceColor)) {
                val side = minOf(maxWidth, maxHeight) - 24.dp
                val areaWidth = maxWidth
                val density = androidx.compose.ui.platform.LocalDensity.current
                Box(Modifier.fillMaxSize()) {
                val layoutNow by rememberUpdatedState(layout)
                Box(
                    modifier = Modifier
                        .align(Alignment.Center)
                        .size(side)
                        .studioFrame()
                        .background(Color(0xFFF4F1EA))
                        .pointerInput(Unit) {
                            awaitEachGesture {
                                val down = awaitFirstDown(requireUnconsumed = false)
                        lastTouchAt = SystemClock.uptimeMillis()
                                val viewSize = size.width.toFloat()
                                val l0 = layoutNow
                                val proj0 = LayoutRenderer.Projector(l0.camera, viewSize)
                                val hit = LayoutRenderer.hitTest(l0, proj0, down.position.x, down.position.y)
                                if (hit != null) selectedId = hit
                                val startObj = l0.byId(hit)
                                val startPt = startObj?.let { proj0.pointOnPlane(down.position.x, down.position.y, it.base.y) }
                                var prev = down.position
                                var moved = false
                                var multi = false
                                var prevDist = 0f
                                var prevCen = Offset.Zero
                                while (true) {
                                    val ev = awaitPointerEvent()
                                    val pressed = ev.changes.filter { it.pressed }
                                    if (pressed.isEmpty()) break
                                    if (pressed.size >= 2) {
                                        val a = pressed[0].position
                                        val b = pressed[1].position
                                        val dist = (a - b).getDistance()
                                        val cen = (a + b) / 2f
                                        if (!multi) {
                                            multi = true
                                        } else if (dist > 1f) {
                                            val pan = cen - prevCen
                                            edit { l ->
                                                val cam = l.camera
                                                val p = LayoutRenderer.Projector(cam, viewSize)
                                                val k = cam.distance / p.focal
                                                val r = p.groundRight
                                                val fw = p.groundForward
                                                val t = cam.target
                                                l.copy(camera = cam.copy(
                                                    distance = (cam.distance * prevDist / dist).coerceIn(2f, 120f),
                                                    target = Vec3(
                                                        t.x - (r.x * pan.x - fw.x * pan.y) * k,
                                                        t.y,
                                                        t.z - (r.z * pan.x - fw.z * pan.y) * k,
                                                    ),
                                                ))
                                            }
                                        }
                                        prevDist = dist
                                        prevCen = cen
                                        moved = true
                                    } else if (!multi) {
                                        val p = pressed[0].position
                                        if ((p - down.position).getDistance() > 8f) moved = true
                                        if (moved) {
                                            if (startObj != null && startPt != null) {
                                                val cur = proj0.pointOnPlane(p.x, p.y, startObj.base.y)
                                                if (cur != null) edit { l ->
                                                    l.update(startObj.id) { o ->
                                                        o.copy(base = Vec3(
                                                            startObj.base.x + cur.x - startPt.x,
                                                            o.base.y,
                                                            startObj.base.z + cur.z - startPt.z,
                                                        ))
                                                    }
                                                }
                                            } else {
                                                val d = p - prev
                                                edit { l ->
                                                    l.copy(camera = l.camera.copy(
                                                        azimuthDeg = l.camera.azimuthDeg - d.x * 0.3f,
                                                        elevationDeg = (l.camera.elevationDeg + d.y * 0.2f).coerceIn(-5f, 85f),
                                                    ))
                                                }
                                            }
                                        }
                                        prev = p
                                    }
                                    ev.changes.forEach { it.consume() }
                                }
                                if (!moved && hit == null) selectedId = null
                        lastTouchAt = SystemClock.uptimeMillis()
                            }
                        },
                ) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val proj = LayoutRenderer.Projector(layout.camera, size.width)
                        // Ground grid
                        val pts = FloatArray(4)
                        for (i in -20..20 step 2) {
                            val a = proj.project(i.toFloat(), 0f, -20f, pts, 0)
                            val b = proj.project(i.toFloat(), 0f, 20f, pts, 2)
                            if (a > 0 && b > 0) drawLine(Color(0x22000000), Offset(pts[0], pts[1]), Offset(pts[2], pts[3]))
                            val c = proj.project(-20f, 0f, i.toFloat(), pts, 0)
                            val d = proj.project(20f, 0f, i.toFloat(), pts, 2)
                            if (c > 0 && d > 0) drawLine(Color(0x22000000), Offset(pts[0], pts[1]), Offset(pts[2], pts[3]))
                        }
                        for (f in LayoutRenderer.faces(layout, proj)) {
                            val o = layout.objects[f.objIndex]
                            val path = Path().apply {
                                moveTo(f.pts[0], f.pts[1])
                                for (k in 2 until f.pts.size step 2) lineTo(f.pts[k], f.pts[k + 1])
                                close()
                            }
                            val base = objectColor(o.id, o.soft)
                            drawPath(path, Color(base.red * f.shade, base.green * f.shade, base.blue * f.shade))
                            if (o.id == selectedId) {
                                drawPath(path, Color(0xFFFFB300), style = Stroke(width = 2f))
                            } else if (!o.soft && o.shape == Shape.BOX) {
                                drawPath(path, Color(0x66000000), style = Stroke(width = 1f))
                            }
                        }
                    }
                    Text(
                        "Drag a shape to move it · drag empty space to orbit · two fingers to zoom/pan",
                        fontSize = 11.sp, color = Color.DarkGray,
                        modifier = Modifier.align(Alignment.BottomCenter).padding(4.dp),
                    )
                }

                    val showFull = fullFresh && fullVersion == version && pipelineState.preview != null &&
                        pipelineState.stage != GenerationStage.ERROR && pipelineState.stage != GenerationStage.STOPPED
                    val shown: Bitmap = when {
                        showAiView -> controlPreview
                        showFull -> pipelineState.preview!!
                        liveImage != null -> liveImage!!
                        else -> controlPreview
                    }
                    val defaultOffset = with(density) { IntOffset((areaWidth - aiSide - 16.dp).roundToPx().coerceAtLeast(0), 16.dp.roundToPx()) }
                    FloatingWindow(
                        title = if (showAiView) "What the AI sees" else "AI picture",
                        image = shown.asImageBitmap(),
                        offset = aiOffset ?: defaultOffset,
                        side = aiSide,
                        folded = aiFolded,
                        onMove = { aiOffset = it },
                        onResize = { aiSide = it },
                        onFold = { aiFolded = !aiFolded },
                        footer = when {
                            showAiView -> "hard = crisp lines, soft = blurred"
                            showFull -> "Full painting · step ${pipelineState.step}/${pipelineState.totalSteps}"
                            liveImage != null -> "Live · ${sdxs.lastFrameMs} ms/frame" +
                                if (sdxs.lastFrameMs > 0) " (~${1000 / sdxs.lastFrameMs} fps)" else ""
                            !sdxsPresent -> "Live preview not found — Setup (⚙)"
                            else -> sdxs.statusMessage
                        } + (toast?.let { "  ·  $it" } ?: ""),
                    )
                }
            }

            // ===================== DOCK =====================
            if (dockOpen) {
                DockResizeHandle(dockWidth) { dockWidth = it }
                StudioDock(
                    width = dockWidth,
                    tabs = listOf(
                        BoxIcon to "Shape",
                        Icons.Outlined.AutoAwesome to "AI",
                        Icons.Outlined.Settings to "Setup",
                    ),
                    selected = dockTab,
                    onSelect = { dockTab = it },
                ) {
                    when (dockTab) {
                        0 -> if (sel == null) {
                            SectionTitle("Shape")
                            Hint("Add a shape from the left, or tap one in the 3D view. Name each one (\"toyota camry\", \"pine tree\") — the names go into the prompt with where they sit.")
                            Row {
                                TextButton({ edit { Layout.starterTemple().copy(style = it.style) }; selectedId = null }) { Text("Starter temple") }
                                TextButton({ edit { it.copy(objects = emptyList()) }; selectedId = null }) { Text("Clear all", color = Color(0xFFC62828)) }
                            }
                        } else {
                            SectionTitle(sel.shape.title)
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                OutlinedTextField(
                                    value = sel.label,
                                    onValueChange = { v -> edit { it.update(sel.id) { o -> o.copy(label = v) } } },
                                    placeholder = { Text("what is it?") },
                                    singleLine = true,
                                    modifier = Modifier.weight(1f),
                                )
                                ToolIcon(Icons.Outlined.Mic, "Say it", { onMic() }, selected = listening)
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                FilterChip(!sel.soft, { edit { it.update(sel.id) { o -> o.copy(soft = false) } } }, { Text("Hard: buildings") })
                                FilterChip(sel.soft, { edit { it.update(sel.id) { o -> o.copy(soft = true) } } }, { Text("Soft: nature") })
                            }
                            MiniSlider("Width", sel.size.x, { v -> edit { it.update(sel.id) { o -> o.copy(size = Vec3(v, o.size.y, o.size.z)) } } }, 0.1f..20f, 150, "%.1f".format(sel.size.x))
                            MiniSlider("Height", sel.size.y, { v -> edit { it.update(sel.id) { o -> o.copy(size = Vec3(o.size.x, v, o.size.z)) } } }, 0.1f..20f, 150, "%.1f".format(sel.size.y))
                            MiniSlider("Depth", sel.size.z, { v -> edit { it.update(sel.id) { o -> o.copy(size = Vec3(o.size.x, o.size.y, v)) } } }, 0.1f..20f, 150, "%.1f".format(sel.size.z))
                            MiniSlider("Lift", sel.base.y, { v -> edit { it.update(sel.id) { o -> o.copy(base = Vec3(o.base.x, v, o.base.z)) } } }, -3f..20f, 150, "%.1f".format(sel.base.y))
                            MiniSlider("Turn", sel.yaw, { v -> edit { it.update(sel.id) { o -> o.copy(yaw = v) } } }, -180f..180f, 150, "${sel.yaw.toInt()}°")
                            MiniSlider("Tilt", sel.roll, { v -> edit { it.update(sel.id) { o -> o.copy(roll = v) } } }, -45f..45f, 150, "${sel.roll.toInt()}°")
                        }
                        1 -> {
                            SectionTitle("Style")
                            for (pair in SketchStyle.entries.chunked(2)) {
                                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    for (st in pair) FilterChip(layout.style == st, { edit { it.copy(style = st) } }, { Text(st.title) })
                                }
                            }
                            MiniSlider("Follow the layout", controlScale, { controlScale = it; version++ }, 0.3f..1.3f, 120, "%.2f".format(controlScale))
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Switch(checked = autoFull, onCheckedChange = { autoFull = it }, enabled = engineReady)
                                Text("  Full painting when I stop", fontSize = 13.sp)
                            }
                            SectionTitle("What the AI is told")
                            Hint(prompt)
                        }
                        else -> {
                            SectionTitle("Live preview (one-step)")
                            Hint(
                                when {
                                    sdxs.isReady -> liveError?.let { "Error: $it" } ?: sdxs.statusMessage
                                    !sdxsPresent -> "Not installed — import the sdxs_512 folder."
                                    else -> sdxs.statusMessage
                                },
                            )
                            SectionTitle("Full painter")
                            Hint(
                                when {
                                    !modelsPresentState -> "Not installed (optional)."
                                    !engineReady -> activeEngine.statusMessage
                                    pipelineState.stage == GenerationStage.ERROR -> "Failed: ${pipelineState.error}"
                                    else -> "Ready"
                                },
                            )
                            importStatus?.let { Hint(it) }
                            ModelsSetupPanel(onChanged = ::reloadModels, onImportCopy = { pickLauncher.launch(null) })
                            SectionTitle("Voice")
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Switch(AppSettings.listenWhileDrawing, { AppSettings.setListenWhileDrawing(context, it) })
                                Text("  Listen while I draw", fontSize = 13.sp)
                            }
                            Hint("Adding a shape opens the mic for its name; it closes ~5 s later if you say nothing.")
                        }
                    }
                }
            }
        }
    }

    if (showSave) {
        SaveDialog(
            initialName = projectName ?: Projects.defaultName(Projects.Kind.LAYOUT),
            onSave = { name ->
                showSave = false
                val ai = pipelineState.preview?.takeIf { fullVersion == version } ?: liveImage
                runCatching { Projects.saveLayout(context, name, layout, ai, ai ?: controlPreview) }
                    .onSuccess { projectName = name; toast = "Saved “$name”" }
                    .onFailure { toast = "Couldn't save: ${it.message}" }
            },
            onDismiss = { showSave = false },
        )
    }
    if (showOpen) {
        OpenDialog(
            kind = Projects.Kind.LAYOUT,
            onOpen = { e ->
                showOpen = false
                runCatching { Projects.loadLayout(e) }
                    .onSuccess { l -> layout = l; version++; selectedId = null; projectName = e.name; toast = "Opened “${e.name}”" }
                    .onFailure { toast = "Couldn't open: ${it.message}" }
            },
            onDismiss = { showOpen = false },
        )
    }
}

@Composable
private fun SizeSlider(label: String, value: Float, range: ClosedFloatingPointRange<Float>, onChange: (Float) -> Unit) {
    Text("$label: ${"%.1f".format(value)}", fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp))
    Slider(value = value.coerceIn(range.start, range.endInclusive), onValueChange = onChange, valueRange = range,
        modifier = Modifier.height(28.dp))
}

@Composable
private fun TextButtonSmall(text: String, onClick: () -> Unit) {
    androidx.compose.material3.TextButton(onClick = onClick) { Text(text, fontSize = 12.sp) }
}

/** A calm colour per shape; soft shapes are greener / lighter so they read as "nature". */
private fun objectColor(id: Int, soft: Boolean): Color {
    val hue = ((id * 67) % 360).toFloat()
    val hsv = floatArrayOf(if (soft) 110f + (id * 23 % 50) else hue, if (soft) 0.35f else 0.18f, 0.95f)
    return Color(android.graphics.Color.HSVToColor(hsv))
}

private const val FULL_AFTER_STILL_MS = 1500L
