@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package com.chao.scenbox.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Redo
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowDownward
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Brush
import androidx.compose.material.icons.outlined.CenterFocusStrong
import androidx.compose.material.icons.outlined.CenterFocusWeak
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Image as ImageIcon
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.HighQuality
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.MergeType
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.OpenWith
import androidx.compose.material.icons.outlined.Palette
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.RestartAlt
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material.icons.outlined.VisibilityOff
import androidx.compose.material.icons.outlined.ZoomOutMap
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.Switch
import androidx.compose.material3.TextButton
import androidx.compose.ui.unit.IntOffset
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.chao.scenbox.ai.StubDiffusionEngine
import com.chao.scenbox.project.Projects
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke as DrawStroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.PointerType
import androidx.compose.ui.input.pointer.isSecondaryPressed
import androidx.compose.ui.input.pointer.isTertiaryPressed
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
import com.chao.scenbox.sketch.DEFAULT_BRUSH
import com.chao.scenbox.sketch.DepthOfField
import com.chao.scenbox.sketch.FollowLines
import com.chao.scenbox.sketch.MAX_BRUSH
import com.chao.scenbox.sketch.MIN_BRUSH
import com.chao.scenbox.sketch.PenGesture
import com.chao.scenbox.sketch.PenInput
import com.chao.scenbox.sketch.Sketch
import com.chao.scenbox.sketch.SketchConditioning
import com.chao.scenbox.sketch.SketchPoint
import com.chao.scenbox.sketch.SketchStyle
import com.chao.scenbox.sketch.VoiceLabeler
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.hypot

private enum class PaintTool { PEN, ERASER, MOVE }

/**
 * Paint persona (Affinity-style layout, 2026-12-11):
 *   top bar   — personas · the tool's own settings · undo/redo · dock · ?
 *   tool rail — pen, eraser, move, colour, name it (mic), paint / full / stop
 *   main      — your canvas and the AI painting, side by side, both big
 *   dock      — Layers · Colours · AI · Setup
 *
 * Gestures on the canvas: pen or one finger paints; two-finger tap = undo,
 * three-finger tap = redo; pinch / two-finger drag = zoom and pan the view.
 * Pen: double-press = eraser, squeeze = name the colour, slide = brush size.
 */
@Composable
fun SketchScreen(
    engine: DiffusionEngine,
    modelsPresent: Boolean,
    personas: @Composable RowScope.() -> Unit = {},
    help: @Composable RowScope.() -> Unit = {},
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    // ---- the painting + undo/redo history (whole sketch, so layer edits undo too) ----
    var sketch by remember { mutableStateOf(Sketch()) }
    val undoStack = remember { mutableStateListOf<Sketch>() }
    val redoStack = remember { mutableStateListOf<Sketch>() }
    var lastEditAt by remember { mutableLongStateOf(0L) }
    /** [coalesce]: slider drags and move gestures make one undo step, not hundreds. */
    fun edit(new: Sketch, coalesce: Boolean = false) {
        if (new == sketch) return
        val now = SystemClock.uptimeMillis()
        if (!coalesce || now - lastEditAt > 700) {
            undoStack.add(sketch)
            if (undoStack.size > 100) undoStack.removeAt(0)
            redoStack.clear()
        }
        lastEditAt = now
        sketch = new
    }
    fun undo() { if (undoStack.isNotEmpty()) { redoStack.add(sketch); sketch = undoStack.removeAt(undoStack.lastIndex) } }
    fun redo() { if (redoStack.isNotEmpty()) { undoStack.add(sketch); sketch = redoStack.removeAt(redoStack.lastIndex) } }

    // ---- engine + pipeline ----
    var activeEngine by remember { mutableStateOf(engine) }
    var modelsPresentState by remember { mutableStateOf(modelsPresent) }
    val pipeline = remember(activeEngine) { GenerationPipeline(activeEngine, scope) }
    val pipelineState by pipeline.state.collectAsState()
    var loadAttempt by remember { mutableStateOf(0) }
    LaunchedEffect(modelsPresentState, activeEngine, loadAttempt) {
        if (modelsPresentState && !activeEngine.isReady) activeEngine.load()
    }
    val engineReady = activeEngine.isReady
    /** After a rescan / new pick in Setup → Models: rebuild the engine on the chosen folders. */
    fun reloadModels() {
        ModelManager.scan(context, force = true)
        runCatching { activeEngine.release() }
        modelsPresentState = ModelManager.allPresent(context)
        activeEngine = if (modelsPresentState) QnnDiffusionEngine(context.applicationContext) else StubDiffusionEngine()
    }
    // Coming back from the "All files access" settings page: look again.
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
        if (!modelsPresentState && ModelManager.hasAllFilesAccess()) {
            ModelManager.scan(context, force = true)
            if (ModelManager.allPresent(context)) reloadModels()
        }
    }
    // Focus, blur and the selected layer don't change what the AI paints (depth of
    // field is applied afterwards), so they don't restart it.
    val paintKey = sketch.copy(focusLayerId = null, blur = 0f, activeLayerId = 0L)
    LaunchedEffect(paintKey, engineReady) {
        if (!engineReady || sketch.isEmpty) return@LaunchedEffect
        delay(AUTO_REPAINT_DELAY_MS)
        val snapshot = sketch
        pipeline.restartRough("Rough sketch") { SketchConditioning.buildRequest(snapshot) }
    }

    // ---- import ----
    var importing by remember { mutableStateOf(false) }
    var importStatus by remember { mutableStateOf<String?>(null) }
    val pickLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        importing = true
        importStatus = "Importing… the big files take a while, leave the app open."
        scope.launch {
            try {
                val results = withContext(Dispatchers.IO) { ModelImporter.importTree(context, uri) }
                val mb = results.sumOf { it.bytesCopied } / 1_048_576
                val allOk = ModelManager.allPresent(context)
                importStatus = "Imported ${results.joinToString { it.bundleId }} ($mb MB). " +
                    if (allOk) "All painter models present." else ModelImporter.missingSummary(context)
                if (allOk) {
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

    // ---- tools ----
    var tool by remember { mutableStateOf(PaintTool.PEN) }
    var brush by remember { mutableStateOf(DEFAULT_BRUSH) }
    var currentColor by remember { mutableStateOf(PALETTE[0]) }
    var brushFlashAt by remember { mutableLongStateOf(0L) }
    fun changeBrush(factor: Float) {
        brush = (brush * factor).coerceIn(MIN_BRUSH, MAX_BRUSH)
        if (tool == PaintTool.MOVE) tool = PaintTool.PEN
        brushFlashAt = SystemClock.uptimeMillis()
    }
    var dockOpen by remember { mutableStateOf(true) }
    var dockTab by remember { mutableStateOf(0) }
    var dockWidth by remember { mutableStateOf(300.dp) }
    // Floating AI window (position in px inside the workspace; null = top-right default).
    var aiOffset by remember { mutableStateOf<IntOffset?>(null) }
    var aiSide by remember { mutableStateOf(380.dp) }
    var aiFolded by remember { mutableStateOf(false) }
    // Projects
    var projectName by remember { mutableStateOf<String?>(null) }
    var showSave by remember { mutableStateOf(false) }
    var showOpen by remember { mutableStateOf(false) }
    var toast by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(toast) { if (toast != null) { delay(2500); toast = null } }

    // ---- voice names ----
    val voice = remember { VoiceLabeler(context.applicationContext) }
    DisposableEffect(voice) { onDispose { voice.stop() } }
    var listening by remember { mutableStateOf(false) }
    var heard by remember { mutableStateOf("") }
    var voiceStatus by remember { mutableStateOf<String?>(null) }
    fun applyLabel(text: String) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        edit(sketch.nameColor(currentColor, clean))
        val next = PALETTE.firstOrNull { it !in sketch.colorNames }
        voiceStatus = "This colour = \"$clean\""
        if (next != null) currentColor = next
    }
    // "Listen while I draw": the mic opens when you start painting an
    // unnamed colour and closes ~5 s after your last stroke if nothing was said.
    var autoListening by remember { mutableStateOf(false) }
    var drawingNow by remember { mutableStateOf(false) }
    var lastStrokeAt by remember { mutableLongStateOf(0L) }
    fun startListening(auto: Boolean = false) {
        heard = ""; listening = true; voiceStatus = null; autoListening = auto
        voice.listen(
            onPartial = { heard = it },
            onResult = { text -> listening = false; autoListening = false; heard = text; applyLabel(text) },
            onError = { msg ->
                listening = false
                // The recogniser gives up after a few silent seconds; while you're
                // still drawing (or just stopped), quietly open it again.
                val recent = drawingNow || SystemClock.uptimeMillis() - lastStrokeAt < AUTO_LISTEN_GRACE_MS
                if (autoListening && recent) startListening(auto = true) else { autoListening = false; if (!autoListening) voiceStatus = msg.takeIf { !auto } }
            },
        )
    }
    LaunchedEffect(listening, autoListening) {
        while (listening && autoListening) {
            delay(400)
            if (!drawingNow && heard.isBlank() && SystemClock.uptimeMillis() - lastStrokeAt > AUTO_LISTEN_GRACE_MS) {
                voice.stop(); listening = false; autoListening = false
            }
        }
    }
    fun onStrokeStart() {
        drawingNow = true
        if (AppSettings.listenWhileDrawing && !listening && tool == PaintTool.PEN && sketch.nameOf(currentColor) == null &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        ) startListening(auto = true)
    }
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startListening(auto = false) else voiceStatus = "Microphone permission denied — type the name instead."
    }
    fun onMicTapped() {
        if (listening) { voice.stop(); listening = false; return }
        val ok = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        if (ok) startListening(auto = false) else micPermission.launch(Manifest.permission.RECORD_AUDIO)
    }
    LaunchedEffect(Unit) {
        PenInput.gestures.collect { g ->
            when (g) {
                PenGesture.DOUBLE_TAP, PenGesture.TOGGLE_ERASER ->
                    tool = if (tool == PaintTool.ERASER) PaintTool.PEN else PaintTool.ERASER
                PenGesture.SQUEEZE -> onMicTapped()
                PenGesture.SLIDE_UP -> changeBrush(BRUSH_STEP)
                PenGesture.SLIDE_DOWN -> changeBrush(1f / BRUSH_STEP)
            }
        }
    }

    val hintPreview: Bitmap = remember(sketch) { SketchConditioning.renderSquint(sketch) }
    val promptPreview = remember(sketch) { SketchConditioning.buildPrompt(sketch) }
    val canGenerate = modelsPresentState && engineReady && !sketch.isEmpty

    // View zoom / pan of the canvas (two fingers); reset with the button.
    var viewScale by remember { mutableStateOf(1f) }  // 1 = paper fits the workspace
    var viewOffset by remember { mutableStateOf(Offset.Zero) }

    Column(Modifier.fillMaxSize()) {
        // ===================== TOP BAR =====================
        StudioTopBar(
            personas = personas,
            context = {
                when (tool) {
                    PaintTool.PEN -> {
                        Box(Modifier.size(28.dp).background(Color(currentColor), CircleShape).border(1.dp, Color.Gray, CircleShape))
                        Text(sketch.nameOf(currentColor) ?: "unnamed colour", fontSize = 13.sp)
                        MiniSlider("Size", brushFraction(brush), { brush = brushFromFraction(it); brushFlashAt = SystemClock.uptimeMillis() }, width = 180)
                        Text("on “${sketch.activeLayer.name}”", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    PaintTool.ERASER -> {
                        MiniSlider("Size", brushFraction(brush), { brush = brushFromFraction(it); brushFlashAt = SystemClock.uptimeMillis() }, width = 180)
                        Text("erases on “${sketch.activeLayer.name}” only", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    PaintTool.MOVE -> {
                        Text("Moving “${sketch.activeLayer.name}”: drag to move, pinch to resize", fontSize = 13.sp)
                        ToolIcon(Icons.Outlined.RestartAlt, "Reset this layer's position and size",
                            { edit(sketch.updateLayer(sketch.activeLayerId) { it.copy(dx = 0f, dy = 0f, scale = 1f) }) })
                    }
                }
                if (listening || voiceStatus != null) {
                    Text(if (listening) "Listening… $heard" else voiceStatus.orEmpty(), fontSize = 13.sp, color = Color(0xFF7E57C2))
                }
            },
            end = {
                ToolIcon(Icons.Outlined.Save, "Save", { showSave = true })
                ToolIcon(Icons.Outlined.FolderOpen, "Open", { showOpen = true })
                ToolIcon(Icons.Outlined.ImageIcon, "Export the AI picture to the gallery", {
                    val img = pipelineState.preview
                    if (img == null) toast = "Nothing painted yet"
                    else {
                        val out = if (sketch.focusLayerId != null) DepthOfField.apply(img, sketch) else img
                        toast = if (Projects.exportToGallery(context, projectName ?: Projects.defaultName(Projects.Kind.PAINT), out))
                            "Saved to Pictures/AiAmPainter" else "Couldn't save the picture"
                    }
                })
                ToolIcon(Icons.AutoMirrored.Outlined.Undo, "Undo (two-finger tap)", ::undo, enabled = undoStack.isNotEmpty())
                ToolIcon(Icons.AutoMirrored.Outlined.Redo, "Redo (three-finger tap)", ::redo, enabled = redoStack.isNotEmpty())
                ToolIcon(Icons.Outlined.Layers, if (dockOpen) "Hide panels" else "Show panels", { dockOpen = !dockOpen }, selected = dockOpen)
                help()
            },
        )
        Row(Modifier.weight(1f).fillMaxWidth()) {
            // ===================== TOOL RAIL =====================
            ToolRail {
                ToolIcon(Icons.Outlined.Brush, "Paint brush", { tool = PaintTool.PEN }, selected = tool == PaintTool.PEN)
                ToolIcon(EraserIcon, "Eraser (pen double-press)", { tool = PaintTool.ERASER }, selected = tool == PaintTool.ERASER)
                ToolIcon(Icons.Outlined.OpenWith, "Move / resize layer", { tool = PaintTool.MOVE }, selected = tool == PaintTool.MOVE)
                Spacer(Modifier.height(8.dp))
                Box(
                    Modifier.size(34.dp).background(Color(currentColor), CircleShape).border(2.dp, Color.Gray, CircleShape)
                        .pointerInput(Unit) { awaitEachGesture { awaitFirstDown(); dockOpen = true; dockTab = 1 } },
                )
                ToolIcon(Icons.Outlined.Palette, "Colours", { dockOpen = true; dockTab = 1 })
                ToolIcon(Icons.Outlined.Mic, if (listening) "Stop listening" else "Name this colour (pen squeeze)", ::onMicTapped, selected = listening)
                Spacer(Modifier.height(8.dp))
                ToolIcon(Icons.Outlined.PlayArrow, "Paint now", { val s = sketch; pipeline.generate { SketchConditioning.buildRequest(s) } },
                    enabled = canGenerate && !pipeline.isGenerating)
                ToolIcon(Icons.Outlined.HighQuality, "Full detail", { val s = sketch; pipeline.requestFullDetail { SketchConditioning.buildRequest(s) } },
                    enabled = canGenerate)
                ToolIcon(Icons.Outlined.Stop, "Stop", { pipeline.stopRefining() }, enabled = pipeline.isGenerating)
                Spacer(Modifier.height(8.dp))
                ToolIcon(Icons.Outlined.ZoomOutMap, "Reset zoom", { viewScale = 1f; viewOffset = Offset.Zero }, enabled = viewScale != 1f || viewOffset != Offset.Zero)
            }

            // ===================== MAIN: the workspace =====================
            // The canvas sits on a grey pasteboard filling the whole main area;
            // pinch / two fingers / hold space to zoom and pan. The AI picture
            // floats on top: drag its title bar, resize from the corner, fold it.
            BoxWithConstraints(Modifier.weight(1f).fillMaxSize().background(WorkspaceColor)) {
                val density = androidx.compose.ui.platform.LocalDensity.current
                SketchCanvas(
                    sketch = sketch,
                    tool = tool,
                    brush = brush,
                    color = currentColor,
                    viewScale = viewScale,
                    viewOffset = viewOffset,
                    brushFlashAt = brushFlashAt,
                    onView = { sc, o -> viewScale = sc; viewOffset = o },
                    onStrokeStart = ::onStrokeStart,
                    onStroke = { pts, erase ->
                        drawingNow = false
                        lastStrokeAt = SystemClock.uptimeMillis()
                        edit(
                            if (erase) sketch.eraseAlong(pts, maxOf(ERASER_RADIUS, brush / 2f))
                            else sketch.addStroke(pts, brush, currentColor),
                        )
                    },
                    onTransform = { dx, dy, f -> edit(sketch.transformActive(dx, dy, f), coalesce = true) },
                    onUndo = ::undo,
                    onRedo = ::redo,
                    modifier = Modifier.fillMaxSize(),
                )
                // Colour key + status, bottom-left of the workspace.
                val key = sketch.labels.joinToString(" · ") { it.text }
                Text(
                    (if (key.isBlank()) "Paint big colour blocks, then name each colour" else key) +
                        if (toast != null) "   ·   $toast" else "",
                    fontSize = 12.sp, maxLines = 1, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.align(Alignment.BottomStart).padding(10.dp),
                )
                val rawPainting = pipelineState.preview
                val painting by produceState<Bitmap?>(rawPainting, rawPainting, sketch.focusLayerId, sketch.blur, sketch.layers, sketch.strokes) {
                    val img = rawPainting
                    value = if (img == null || sketch.focusLayerId == null) img else {
                        val sk = sketch
                        withContext(Dispatchers.Default) { DepthOfField.apply(img, sk) }
                    }
                }
                val defaultOffset = with(density) { IntOffset((maxWidth - aiSide - 16.dp).roundToPx().coerceAtLeast(0), 16.dp.roundToPx()) }
                FloatingWindow(
                    title = "AI painting",
                    image = (painting ?: hintPreview).asImageBitmap(),
                    offset = aiOffset ?: defaultOffset,
                    side = aiSide,
                    folded = aiFolded,
                    onMove = { aiOffset = it },
                    onResize = { aiSide = it },
                    onFold = { aiFolded = !aiFolded },
                    footer = when {
                        !modelsPresentState -> "Painter models not found — Setup (⚙)"
                        !engineReady -> activeEngine.statusMessage
                        pipelineState.stage == GenerationStage.ERROR -> "Failed: ${pipelineState.error}"
                        painting == null -> "Waiting for paint… (how the AI squints at it)"
                        else -> "${pipelineState.stageLabel} · step ${pipelineState.step}/${pipelineState.totalSteps}"
                    },
                )
            }

            // ===================== DOCK =====================
            if (dockOpen) {
                DockResizeHandle(dockWidth) { dockWidth = it }
                StudioDock(
                    width = dockWidth,
                    tabs = listOf(
                        Icons.Outlined.Layers to "Layers",
                        Icons.Outlined.Palette to "Colours",
                        Icons.Outlined.AutoAwesome to "AI",
                        Icons.Outlined.Settings to "Setup",
                    ),
                    selected = dockTab,
                    onSelect = { dockTab = it },
                ) {
                    when (dockTab) {
                        0 -> LayersPanel(sketch, onChange = { s, c -> edit(s, c) }, onSelect = { sketch = sketch.selectLayer(it) })
                        1 -> ColoursPanel(
                            sketch = sketch,
                            current = currentColor,
                            onPick = { currentColor = it; if (tool == PaintTool.MOVE) tool = PaintTool.PEN },
                            onName = ::applyLabel,
                            onMic = ::onMicTapped,
                            listening = listening,
                            onChange = { edit(it) },
                        )
                        2 -> AiPanel(sketch, promptPreview, onChange = { s, c -> edit(s, c) })
                        else -> SetupPanel(
                            modelsPresent = modelsPresentState,
                            engine = activeEngine,
                            importing = importing,
                            importStatus = importStatus,
                            onImport = { pickLauncher.launch(null) },
                            onRetry = { loadAttempt++ },
                            onModelsChanged = ::reloadModels,
                        )
                    }
                }
            }
        }
    }

    if (showSave) {
        SaveDialog(
            initialName = projectName ?: Projects.defaultName(Projects.Kind.PAINT),
            onSave = { name ->
                showSave = false
                val thumb = SketchConditioning.renderPainting(sketch, 256)
                runCatching { Projects.savePainting(context, name, sketch, pipelineState.preview, pipelineState.preview ?: thumb) }
                    .onSuccess { projectName = name; toast = "Saved “$name”" }
                    .onFailure { toast = "Couldn't save: ${it.message}" }
            },
            onDismiss = { showSave = false },
        )
    }
    if (showOpen) {
        OpenDialog(
            kind = Projects.Kind.PAINT,
            onOpen = { e ->
                showOpen = false
                runCatching { Projects.loadPainting(e) }
                    .onSuccess { loaded -> edit(loaded); projectName = e.name; viewScale = 1f; viewOffset = Offset.Zero; toast = "Opened “${e.name}”" }
                    .onFailure { toast = "Couldn't open: ${it.message}" }
            },
            onDismiss = { showOpen = false },
        )
    }
}

// ============================================================ panels

@Composable
private fun LayersPanel(sketch: Sketch, onChange: (Sketch, Boolean) -> Unit, onSelect: (Long) -> Unit) {
    val active = sketch.activeLayer
    var nameDraft by remember(active.id, active.name) { mutableStateOf(active.name) }
    Row(verticalAlignment = Alignment.CenterVertically) {
        SectionTitle("Layers")
        Spacer(Modifier.weight(1f))
        ToolIcon(Icons.Outlined.Add, "New layer (in front of the selected one)", { onChange(sketch.addLayer(), false) })
    }
    Hint("▲ Foreground")
    for (layer in sketch.layers.reversed()) {
        val selected = layer.id == active.id
        val thumb = remember(layer, sketch.strokes) { SketchConditioning.renderLayerThumb(sketch, layer.id, 64) }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .background(if (selected) Color(0x337E57C2) else Color.Transparent)
                .border(1.dp, if (selected) Color(0xFF7E57C2) else Color(0x22888888))
                .pointerInput(layer.id) { awaitEachGesture { awaitFirstDown(); onSelect(layer.id) } }
                .padding(2.dp),
        ) {
            ToolIcon(
                if (layer.visible) Icons.Outlined.Visibility else Icons.Outlined.VisibilityOff,
                if (layer.visible) "Hide layer" else "Show layer",
                { onChange(sketch.updateLayer(layer.id) { it.copy(visible = !it.visible) }, false) },
            )
            Image(thumb.asImageBitmap(), layer.name, Modifier.size(40.dp).border(1.dp, Color.Gray))
            Text(
                layer.name, maxLines = 1, fontSize = 14.sp,
                color = if (layer.visible) Color.Unspecified else Color.Gray,
                modifier = Modifier.weight(1f).padding(start = 6.dp),
            )
            ToolIcon(
                if (sketch.focusLayerId == layer.id) Icons.Outlined.CenterFocusStrong else Icons.Outlined.CenterFocusWeak,
                if (sketch.focusLayerId == layer.id) "In focus (tap to clear)" else "Focus on this layer (depth of field)",
                { onChange(sketch.toggleFocus(layer.id), false) },
                selected = sketch.focusLayerId == layer.id,
            )
        }
    }
    Hint("▼ Background")

    SectionTitle("Selected: ${active.name}")
    Row(verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(nameDraft, { nameDraft = it }, singleLine = true, modifier = Modifier.weight(1f),
            placeholder = { Text("cave, flowers, sky…") })
        TextButton({ onChange(sketch.renameLayer(active.id, nameDraft), false) }, enabled = nameDraft.isNotBlank() && nameDraft != active.name) { Text("Name") }
    }
    MiniSlider("Opacity", active.opacity, { v -> onChange(sketch.updateLayer(active.id) { it.copy(opacity = v) }, true) },
        width = 150, valueText = "${(active.opacity * 100).toInt()}%")
    Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
        ToolIcon(Icons.Outlined.ArrowUpward, "Bring forward", { onChange(sketch.moveLayer(active.id, +1), false) },
            enabled = sketch.depthRank(active.id) < sketch.layers.size - 1)
        ToolIcon(Icons.Outlined.ArrowDownward, "Send back", { onChange(sketch.moveLayer(active.id, -1), false) },
            enabled = sketch.depthRank(active.id) > 0)
        ToolIcon(Icons.Outlined.ContentCopy, "Duplicate layer", { onChange(sketch.duplicateLayer(active.id), false) })
        ToolIcon(Icons.Outlined.MergeType, "Merge into the layer behind", { onChange(sketch.mergeDown(active.id), false) },
            enabled = sketch.depthRank(active.id) > 0)
        ToolIcon(Icons.Outlined.Delete, "Delete layer", { onChange(sketch.deleteLayer(active.id), false) }, tint = Color(0xFFC62828))
    }
}

@Composable
private fun ColoursPanel(
    sketch: Sketch,
    current: Int,
    onPick: (Int) -> Unit,
    onName: (String) -> Unit,
    onMic: () -> Unit,
    listening: Boolean,
    onChange: (Sketch) -> Unit,
) {
    var typed by remember { mutableStateOf("") }
    SectionTitle("Colours")
    Hint("Each colour is a key: name it once (\"water\") and everything painted in it means that.")
    // Palette grid, 6 per row, with names under them.
    for (row in PALETTE.chunked(5)) {
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            for (c in row) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.width(46.dp)) {
                    Box(
                        Modifier.size(if (c == current) 38.dp else 32.dp)
                            .background(Color(c), CircleShape)
                            .border(if (c == current) 3.dp else 1.dp, if (c == current) Color(0xFF7E57C2) else Color.Gray, CircleShape)
                            .pointerInput(c) { awaitEachGesture { awaitFirstDown(); onPick(c) } },
                    )
                    Text((sketch.nameOf(c) ?: "").take(9), fontSize = 10.sp, maxLines = 1)
                }
            }
        }
    }
    SectionTitle("Name the selected colour")
    Row(verticalAlignment = Alignment.CenterVertically) {
        ToolIcon(Icons.Outlined.Mic, if (listening) "Stop listening" else "Say it", onMic, selected = listening)
        OutlinedTextField(typed, { typed = it }, singleLine = true, modifier = Modifier.weight(1f), placeholder = { Text("water") })
        TextButton({ onName(typed); typed = "" }, enabled = typed.isNotBlank()) { Text("Name") }
    }
    if (sketch.labels.isNotEmpty()) {
        SectionTitle("Named colours")
        for (label in sketch.labels) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(14.dp).background(Color(label.color), CircleShape))
                Text(label.text, fontSize = 14.sp, modifier = Modifier.weight(1f).padding(start = 8.dp))
                TextButton({ onChange(sketch.removeLabel(label.id)) }) { Text("Unname") }
                TextButton({ onChange(sketch.eraseLabel(label.id)) }) { Text("Erase", color = Color(0xFFC62828)) }
            }
        }
    }
}

@Composable
private fun AiPanel(sketch: Sketch, prompt: String, onChange: (Sketch, Boolean) -> Unit) {
    SectionTitle("Style")
    for (rowStyles in SketchStyle.entries.chunked(2)) {
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            for (st in rowStyles) FilterChip(sketch.style == st, { onChange(sketch.withStyle(st), false) }, { Text(st.title) })
        }
    }
    SectionTitle("Follow my shapes")
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        for (f in FollowLines.entries) FilterChip(sketch.follow == f, { onChange(sketch.withFollow(f), false) }, { Text(f.title) })
    }
    SectionTitle("Keep my colours")
    MiniSlider("Colours", sketch.colourKeep, { onChange(sketch.withColourKeep(it), true) }, width = 170,
        valueText = if (sketch.colourKeep <= 0f) "Off" else "${(sketch.colourKeep * 100).toInt()}%")
    Hint("Higher: the AI starts from your painted colours. Off: it only follows your lines and words.")
    SectionTitle("Depth of field")
    Hint(
        if (sketch.focusLayerId == null) "Tap the focus icon on a layer (Layers panel). Layers in front of it blur a lot, behind it a little."
        else "Focus: “${sketch.layers.firstOrNull { it.id == sketch.focusLayerId }?.name}”",
    )
    MiniSlider("Blur", sketch.blur, { onChange(sketch.withBlur(it), true) }, width = 170, valueText = "${(sketch.blur * 100).toInt()}%")
    SectionTitle("What the AI is told")
    Hint(prompt.ifBlank { "(name colours or layers to add words)" })
}

@Composable
private fun SetupPanel(
    modelsPresent: Boolean,
    engine: DiffusionEngine,
    importing: Boolean,
    importStatus: String?,
    onImport: () -> Unit,
    onRetry: () -> Unit,
    onModelsChanged: () -> Unit,
) {
    val context = LocalContext.current
    SectionTitle("Painter")
    Hint(if (modelsPresent) engine.statusMessage else "Painter models not found yet — see Models below.")
    if (importing) Hint("Importing…")
    importStatus?.let { Hint(it) }
    ModelsSetupPanel(onChanged = onModelsChanged, onImportCopy = onImport)
    SectionTitle("Voice")
    Row(verticalAlignment = Alignment.CenterVertically) {
        Switch(AppSettings.listenWhileDrawing, { AppSettings.setListenWhileDrawing(context, it) })
        Text("  Listen while I draw", fontSize = 14.sp)
    }
    Hint("Opens the mic when you paint a colour with no name yet; closes ~5 s after you stop if you say nothing.")
    if (modelsPresent && !engine.isReady && engine.statusMessage.startsWith("AI failed")) {
        OutlinedButton(onRetry) { Text("Retry loading") }
    }
    engine.diagnostics?.let { diag ->
        OutlinedButton({
            val send = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(android.content.Intent.EXTRA_SUBJECT, "AiAmPainter NPU diagnostics")
                putExtra(android.content.Intent.EXTRA_TEXT, diag)
            }
            context.startActivity(android.content.Intent.createChooser(send, "Share diagnostics"))
        }) { Text("Share diagnostics") }
    }
    SectionTitle("Gestures")
    Hint(
        "Pen or one finger paints · two-finger tap = undo · three-finger tap = redo · pinch = zoom the view.\n" +
            "Pen: double-press = eraser · squeeze = name colour · slide = brush size" +
            (PenInput.lastSeen?.let { "\nLast pen input: $it" } ?: ""),
    )
}

// ============================================================ canvas

/**
 * The workspace: a grey pasteboard filling the main area with the square
 * canvas ("paper") in the middle.
 *  - Pen: draws straight away (other touches are ignored — palm rejection).
 *  - One finger: draws once it moves, unless a second finger lands first.
 *  - Two / three fingers: a quick tap = undo / redo; moving = zoom and pan.
 *  - Hold space (keyboard): one finger / the pen pans instead of drawing.
 *  - Move tool: one finger drags the selected layer, two fingers pinch it.
 */
@Composable
private fun SketchCanvas(
    sketch: Sketch,
    tool: PaintTool,
    brush: Float,
    color: Int,
    viewScale: Float,
    viewOffset: Offset,
    brushFlashAt: Long,
    onView: (Float, Offset) -> Unit,
    onStrokeStart: () -> Unit,
    onStroke: (points: List<SketchPoint>, erase: Boolean) -> Unit,
    onTransform: (dx: Float, dy: Float, scale: Float) -> Unit,
    onUndo: () -> Unit,
    onRedo: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var current by remember { mutableStateOf<List<SketchPoint>?>(null) }
    var currentErasing by remember { mutableStateOf(false) }
    val latestTool by rememberUpdatedState(tool)
    val latestOnStroke by rememberUpdatedState(onStroke)
    val latestOnStrokeStart by rememberUpdatedState(onStrokeStart)
    val latestOnTransform by rememberUpdatedState(onTransform)
    val latestOnView by rememberUpdatedState(onView)
    val latestOnUndo by rememberUpdatedState(onUndo)
    val latestOnRedo by rememberUpdatedState(onRedo)
    val latestScale by rememberUpdatedState(viewScale)
    val latestOffset by rememberUpdatedState(viewOffset)
    val textPaint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true; textSize = 30f; isFakeBoldText = true
            setShadowLayer(6f, 0f, 0f, android.graphics.Color.WHITE)
        }
    }
    var showBrushRing by remember { mutableStateOf(false) }
    LaunchedEffect(brushFlashAt) {
        if (brushFlashAt == 0L) return@LaunchedEffect
        showBrushRing = true; delay(900); showBrushRing = false
    }

    Canvas(
        modifier = modifier.pointerInput(Unit) {
            awaitEachGesture {
                val down = awaitFirstDown()
                val vw = size.width.toFloat()
                val vh = size.height.toFloat()
                // The paper: a centred square, 92% of the shorter side, before zoom.
                val side = minOf(vw, vh) * PAPER_FRACTION
                val paperTL = Offset((vw - side) / 2f, (vh - side) / 2f)
                fun norm(o: Offset): SketchPoint {
                    val c = (o - latestOffset) / latestScale - paperTL
                    return SketchPoint((c.x / side).coerceIn(-.2f, 1.2f), (c.y / side).coerceIn(-.2f, 1.2f))
                }
                val isPen = down.type == PointerType.Stylus || down.type == PointerType.Eraser
                val startTime = SystemClock.uptimeMillis()
                down.consume()

                // ---- Hold space: pan ----
                if (KeyState.spaceDown) {
                    var prev = down.position
                    while (true) {
                        val event = awaitPointerEvent()
                        val ch = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (!ch.pressed) break
                        latestOnView(latestScale, latestOffset + (ch.position - prev))
                        prev = ch.position
                        event.changes.forEach { it.consume() }
                    }
                    return@awaitEachGesture
                }

                // ---- Move tool ----
                if (latestTool == PaintTool.MOVE) {
                    var prev = down.position
                    var prevDist = 0f
                    var pinching = false
                    while (true) {
                        val event = awaitPointerEvent()
                        val pressed = event.changes.filter { it.pressed }
                        if (pressed.isEmpty()) break
                        if (pressed.size >= 2) {
                            val d = (pressed[0].position - pressed[1].position).getDistance()
                            if (pinching && prevDist > 1f) latestOnTransform(0f, 0f, d / prevDist)
                            pinching = true; prevDist = d
                        } else if (!pinching) {
                            val p = pressed[0].position
                            latestOnTransform((p.x - prev.x) / side / latestScale, (p.y - prev.y) / side / latestScale, 1f)
                            prev = p
                        }
                        event.changes.forEach { it.consume() }
                    }
                    return@awaitEachGesture
                }

                val erase = latestTool == PaintTool.ERASER || down.type == PointerType.Eraser ||
                    currentEvent.buttons.isSecondaryPressed || currentEvent.buttons.isTertiaryPressed
                if (down.type == PointerType.Eraser) PenInput.noteSeen("pen eraser end")
                val pts = mutableListOf(norm(down.position))

                // ---- Pen: draw immediately, ignore other touches ----
                if (isPen) {
                    currentErasing = erase
                    current = pts.toList()
                    if (!erase) latestOnStrokeStart()
                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (!change.pressed) break
                        val p = norm(change.position)
                        val last = pts.last()
                        if (abs(p.x - last.x) + abs(p.y - last.y) > 0.002f / latestScale) { pts.add(p); current = pts.toList() }
                        event.changes.forEach { it.consume() }
                    }
                    current = null
                    latestOnStroke(pts.toList(), erase)
                    return@awaitEachGesture
                }

                // ---- Finger: paint stroke, or a multi-finger gesture ----
                var drawing = false
                var multi = false
                var maxFingers = 1
                var moved = 0f
                var prevCen = Offset.Zero
                var prevDist = 0f
                var prevCount = 0
                val startPos = down.position
                while (true) {
                    val event = awaitPointerEvent()
                    val pressed = event.changes.filter { it.pressed }
                    if (pressed.isEmpty()) break
                    if (!drawing && pressed.size >= 2) {
                        val cen = pressed.fold(Offset.Zero) { a, c -> a + c.position } / pressed.size.toFloat()
                        val dist = (pressed[0].position - pressed[1].position).getDistance()
                        if (!multi || pressed.size != prevCount) {
                            multi = true
                        } else {
                            moved += (cen - prevCen).getDistance() + abs(dist - prevDist)
                            if (moved > 24f) {
                                val f = if (prevDist > 1f) dist / prevDist else 1f
                                val newScale = (latestScale * f).coerceIn(0.3f, 8f)
                                val realF = newScale / latestScale
                                // keep the point under the fingers' centre still while zooming, and follow the pan
                                latestOnView(newScale, cen - (prevCen - latestOffset) * realF)
                            }
                        }
                        prevCen = cen; prevDist = dist; prevCount = pressed.size
                        maxFingers = maxOf(maxFingers, pressed.size)
                        current = null
                    } else if (!multi) {
                        val change = pressed.firstOrNull { it.id == down.id } ?: break
                        val p = change.position
                        if (!drawing && hypot(p.x - startPos.x, p.y - startPos.y) > 10f) {
                            drawing = true; currentErasing = erase
                            if (!erase) latestOnStrokeStart()
                        }
                        if (drawing) {
                            val np = norm(p)
                            val last = pts.last()
                            if (abs(np.x - last.x) + abs(np.y - last.y) > 0.002f / latestScale) { pts.add(np); current = pts.toList() }
                        }
                    }
                    event.changes.forEach { it.consume() }
                }
                current = null
                val quick = SystemClock.uptimeMillis() - startTime < 350 && moved < 24f
                when {
                    multi && quick && maxFingers == 2 -> latestOnUndo()
                    multi && quick && maxFingers >= 3 -> latestOnRedo()
                    multi -> Unit
                    drawing || pts.size == 1 -> latestOnStroke(pts.toList(), erase) // a dab counts
                }
            }
        },
    ) {
        val side = minOf(size.width, size.height) * PAPER_FRACTION
        val tl = Offset((size.width - side) / 2f, (size.height - side) / 2f)
        withTransform({
            translate(viewOffset.x, viewOffset.y)
            scale(viewScale, viewScale, pivot = Offset.Zero)
            translate(tl.x, tl.y)
        }) {
            val w = side
            val h = side
            // paper
            drawRect(Color(SketchConditioning.PAPER), size = androidx.compose.ui.geometry.Size(w, h))
            clipRect(0f, 0f, w, h) {
                fun styleFor(width: Float) = DrawStroke(width = (width * w).coerceAtLeast(1.5f), cap = StrokeCap.Round, join = StrokeJoin.Round)
                fun pathOf(points: List<SketchPoint>): Path = Path().apply {
                    moveTo(points[0].x * w, points[0].y * h)
                    for (i in 1 until points.size) lineTo(points[i].x * w, points[i].y * h)
                }
                for (stroke in sketch.visibleStrokes()) {
                    val c = Color(stroke.color)
                    if (stroke.points.size == 1) {
                        drawCircle(c, radius = (stroke.width * w / 2f).coerceAtLeast(2f), center = Offset(stroke.points[0].x * w, stroke.points[0].y * h))
                    } else {
                        drawPath(pathOf(stroke.points), c, style = styleFor(stroke.width))
                    }
                }
                current?.let { pts ->
                    if (pts.size > 1) {
                        if (currentErasing) drawPath(pathOf(pts), Color(0x55E53935), style = styleFor(maxOf(ERASER_RADIUS * 2f, brush)))
                        else drawPath(pathOf(pts), Color(color), style = styleFor(brush))
                    }
                }
                for (label in sketch.labels) {
                    val b = sketch.bounds(label.strokeIds) ?: continue
                    textPaint.color = android.graphics.Color.BLACK
                    val y = (b[1] * h - 8f).coerceAtLeast(textPaint.textSize)
                    drawContext.canvas.nativeCanvas.drawText(label.text, b[0] * w, y, textPaint)
                }
            }
            drawRect(Color.Gray.copy(alpha = .5f), size = androidx.compose.ui.geometry.Size(w, h), style = DrawStroke(1f / viewScale))
            if (showBrushRing) {
                val r = (brush * w / 2f).coerceAtLeast(2f)
                drawCircle(Color(color).copy(alpha = .35f), r, Offset(w / 2, h / 2))
                drawCircle(Color.DarkGray, r, Offset(w / 2, h / 2), style = DrawStroke(2f / viewScale))
            }
        }
    }
}

/** How much of the workspace's shorter side the paper fills at 100% zoom. */
private const val PAPER_FRACTION = 0.92f

/** Paint colours. Each becomes a key once named ("blue = water"). */
private val PALETTE: List<Int> = listOf(
    0xFF2B2B2E, // ink
    0xFFFFFFFF, // white
    0xFFBFC5CC, // cloud grey
    0xFF7A7F87, // stone
    0xFF8EC5F0, // sky
    0xFF2F6FA8, // deep water
    0xFF6FB3A8, // mist teal
    0xFF4C8A3F, // green
    0xFF2E4D2A, // dark green
    0xFF7A4A2A, // wood
    0xFFC0392B, // red
    0xFFE0A526, // gold
    0xFFE8A0BF, // blossom
    0xFF6B4C9A, // violet
    0xFF1B2433, // night
).map { it.toInt() }

/** Brush width <-> slider position (0..1), log scale: pen line .. big block. */
private fun brushFraction(width: Float): Float =
    (kotlin.math.ln(width / MIN_BRUSH) / kotlin.math.ln(MAX_BRUSH / MIN_BRUSH)).coerceIn(0f, 1f)

private fun brushFromFraction(f: Float): Float =
    (MIN_BRUSH * kotlin.math.exp(f * kotlin.math.ln(MAX_BRUSH / MIN_BRUSH))).coerceIn(MIN_BRUSH, MAX_BRUSH)

private const val AUTO_REPAINT_DELAY_MS = 900L
private const val BRUSH_STEP = 1.3f
private const val ERASER_RADIUS = 0.02f
