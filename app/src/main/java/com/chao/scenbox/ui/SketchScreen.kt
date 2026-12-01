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
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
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
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke as DrawStroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.PointerType
import androidx.compose.ui.input.pointer.isSecondaryPressed
import androidx.compose.ui.input.pointer.isTertiaryPressed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.chao.scenbox.ai.DiffusionEngine
import com.chao.scenbox.ai.GenerationPipeline
import com.chao.scenbox.ai.GenerationStage
import com.chao.scenbox.ai.ModelImporter
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.ai.QnnDiffusionEngine
import com.chao.scenbox.sketch.DEFAULT_BRUSH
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

/**
 * Chao's original idea, as the main screen:
 *
 *   RIGHT — a drawing pad. Draw a shape, then tap the mic and say what it
 *           is ("white pillars"). Everything drawn since the last name
 *           gets that name. Draw lines under them, say "stairs".
 *   LEFT  — the AI painting of it, made on the Pad's NPU, offline.
 *
 * Every edit (a stroke, a name, a style) restarts a quick rough painting
 * after a short pause; Full detail runs the longer pass on demand.
 * Without models the left pane shows exactly what the AI would get — the
 * line hint and the prompt — so the drawing + voice side can be tested
 * before the 2.4 GB of models are on the Pad.
 */
@Composable
fun SketchScreen(
    engine: DiffusionEngine,
    modelsPresent: Boolean,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var sketch by remember { mutableStateOf(Sketch()) }

    // --- Engine + pipeline (same pattern as the 3D editor) -------------
    var activeEngine by remember { mutableStateOf(engine) }
    var modelsPresentState by remember { mutableStateOf(modelsPresent) }
    val pipeline = remember(activeEngine) { GenerationPipeline(activeEngine, scope) }
    val pipelineState by pipeline.state.collectAsState()

    var loadAttempt by remember { mutableStateOf(0) }
    LaunchedEffect(modelsPresentState, activeEngine, loadAttempt) {
        if (modelsPresentState && !activeEngine.isReady) activeEngine.load()
    }

    // Auto-repaint: after any edit, wait for a short pause (so a burst of
    // strokes doesn't restart the NPU on every one), then start a rough.
    val engineReady = activeEngine.isReady
    LaunchedEffect(sketch, engineReady) {
        if (!engineReady || sketch.isEmpty) return@LaunchedEffect
        delay(AUTO_REPAINT_DELAY_MS)
        val snapshot = sketch
        pipeline.restartRough("Rough sketch") { SketchConditioning.buildRequest(snapshot) }
    }

    // --- Model import (folder picker; Files can't reach Android/data) ---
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
        importStatus = "Importing… the big .bin files take a while, leave the app open."
        scope.launch {
            try {
                val results = withContext(Dispatchers.IO) { ModelImporter.importTree(context, uri) }
                val totalMb = results.sumOf { it.bytesCopied } / 1_048_576
                val imported = results.joinToString { "${it.bundleId} (${it.filesCopied} files)" }
                val allOk = ModelManager.allPresent(context)
                importStatus = if (allOk) {
                    "Imported $imported ($totalMb MB). All models present — loading the NPU engine."
                } else {
                    "Imported $imported ($totalMb MB). ${ModelImporter.missingSummary(context)} " +
                        "Tap Import models again and pick the other folder."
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

    // --- Voice labels ----------------------------------------------------
    val voice = remember { VoiceLabeler(context.applicationContext) }
    DisposableEffect(voice) { onDispose { voice.stop() } }
    var listening by remember { mutableStateOf(false) }
    var heard by remember { mutableStateOf("") }
    var voiceStatus by remember { mutableStateOf<String?>(null) }
    var typedLabel by remember { mutableStateOf("") }

    fun applyLabel(text: String) {
        val pending = sketch.unlabelledStrokes().size
        if (pending == 0) {
            voiceStatus = "Draw the shape first, then name it."
            return
        }
        val next = sketch.labelPending(text)
        if (next !== sketch) {
            sketch = next
            voiceStatus = "Named $pending stroke${if (pending == 1) "" else "s"}: \"${text.trim()}\""
        }
    }

    fun startListening() {
        heard = ""
        listening = true
        voiceStatus = null
        voice.listen(
            onPartial = { heard = it },
            onResult = { text ->
                listening = false
                heard = text
                applyLabel(text)
            },
            onError = { msg ->
                listening = false
                voiceStatus = msg
            },
        )
    }

    val micPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) startListening()
        else voiceStatus = "Microphone permission denied — you can still type the label."
    }

    fun onMicTapped() {
        if (listening) {
            voice.stop()
            listening = false
            return
        }
        if (sketch.unlabelledStrokes().isEmpty()) {
            voiceStatus = "Draw the shape first, then tap the mic and say what it is."
            return
        }
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) startListening() else micPermission.launch(Manifest.permission.RECORD_AUDIO)
    }

    // --- Pen tools: pen / eraser, brush size, Xiaomi pen gestures --------
    var erasing by remember { mutableStateOf(false) }
    var brush by remember { mutableStateOf(DEFAULT_BRUSH) }
    fun changeBrush(factor: Float) {
        brush = (brush * factor).coerceIn(MIN_BRUSH, MAX_BRUSH)
        erasing = false
    }
    LaunchedEffect(Unit) {
        PenInput.gestures.collect { gesture ->
            when (gesture) {
                PenGesture.DOUBLE_TAP, PenGesture.TOGGLE_ERASER -> erasing = !erasing
                PenGesture.SQUEEZE -> onMicTapped()
                PenGesture.SLIDE_UP -> changeBrush(BRUSH_STEP)
                PenGesture.SLIDE_DOWN -> changeBrush(1f / BRUSH_STEP)
            }
        }
    }

    // What the AI would get right now (shown when there's no painting yet).
    val hintPreview: Bitmap = remember(sketch) { SketchConditioning.renderHint(sketch) }
    val promptPreview = remember(sketch) { SketchConditioning.buildPrompt(sketch) }

    // safeDrawingPadding: targetSdk 35 draws edge-to-edge, so without it
    // the status line sits under the clock / status bar.
    Column(modifier = Modifier.fillMaxSize().safeDrawingPadding()) {
        Text(
            text = when {
                !modelsPresentState -> "AI models not installed — drawing and voice work; the left side shows what the AI will get."
                !activeEngine.isReady -> "Models found — ${activeEngine.statusMessage}"
                pipelineState.stage == GenerationStage.ERROR ->
                    "Generation failed: ${pipelineState.error ?: activeEngine.statusMessage}"
                else -> "NPU ready — ${pipelineState.stage} ${pipelineState.stageLabel}" +
                    if (pipelineState.totalSteps > 0) " ${pipelineState.step}/${pipelineState.totalSteps}" else ""
            },
            modifier = Modifier.fillMaxWidth().padding(8.dp),
        )
        Row(modifier = Modifier.weight(1f).fillMaxWidth()) {
            // ---------------- LEFT: the AI painting ----------------
            Column(
                modifier = Modifier
                    .weight(1f)
                    .verticalScroll(rememberScrollState())
                    .padding(8.dp),
            ) {
                val painting = pipelineState.preview
                Image(
                    bitmap = (painting ?: hintPreview).asImageBitmap(),
                    contentDescription = if (painting != null) "AI painting" else "Line hint the AI will follow",
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(1f)
                        .border(1.dp, Color.Gray),
                )
                Text(
                    if (painting != null) {
                        "AI painting — ${pipelineState.stage} · ${pipelineState.stageLabel}" +
                            if (pipelineState.totalSteps > 0) " · step ${pipelineState.step}/${pipelineState.totalSteps}" else ""
                    } else {
                        "No painting yet — this is the line hint the AI will follow."
                    },
                    modifier = Modifier.padding(top = 4.dp),
                )
                Row(modifier = Modifier.padding(top = 8.dp)) {
                    val canGenerate = modelsPresentState && activeEngine.isReady &&
                        !pipeline.isGenerating && !sketch.isEmpty
                    Button(
                        onClick = { val s = sketch; pipeline.generate { SketchConditioning.buildRequest(s) } },
                        enabled = canGenerate,
                    ) { Text("Paint") }
                    Spacer(Modifier.width(4.dp))
                    Button(onClick = { pipeline.stopRefining() }, enabled = pipeline.isGenerating) { Text("Stop") }
                    Spacer(Modifier.width(4.dp))
                    Button(
                        onClick = { val s = sketch; pipeline.requestFullDetail { SketchConditioning.buildRequest(s) } },
                        enabled = canGenerate,
                    ) { Text("Full detail") }
                }
                if (!modelsPresentState) {
                    Button(
                        onClick = { pickLauncher.launch(null) },
                        enabled = !importing,
                        modifier = Modifier.padding(top = 8.dp),
                    ) { Text(if (importing) "Importing…" else "Import models") }
                    Text(
                        "Pick the unzipped stable_diffusion_v1_5 folder in Downloads, then tap " +
                            "Import models again and pick controlnet_canny (or a folder holding both).",
                        modifier = Modifier.padding(top = 4.dp),
                    )
                }
                if (modelsPresentState && !activeEngine.isReady &&
                    activeEngine.statusMessage.startsWith("AI failed")
                ) {
                    Row(modifier = Modifier.padding(top = 8.dp)) {
                        Button(onClick = { loadAttempt++ }) { Text("Retry loading AI") }
                        val diag = activeEngine.diagnostics
                        if (diag != null) {
                            Spacer(Modifier.width(8.dp))
                            OutlinedButton(onClick = {
                                val send = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                                    type = "text/plain"
                                    putExtra(android.content.Intent.EXTRA_SUBJECT, "AiAmPainter NPU diagnostics")
                                    putExtra(android.content.Intent.EXTRA_TEXT, diag)
                                }
                                context.startActivity(android.content.Intent.createChooser(send, "Share diagnostics"))
                            }) { Text("Share diagnostics") }
                        }
                    }
                    activeEngine.diagnostics?.let { diag ->
                        androidx.compose.foundation.text.selection.SelectionContainer {
                            Text(
                                diag,
                                style = androidx.compose.material3.MaterialTheme.typography.bodySmall,
                                modifier = Modifier.padding(top = 4.dp),
                            )
                        }
                    }
                }
                importStatus?.let { Text(it, modifier = Modifier.padding(top = 4.dp)) }
                Text(
                    "Prompt: ${promptPreview.ifBlank { "(name something to add words)" }}",
                    modifier = Modifier.padding(top = 8.dp),
                )
            }

            // ---------------- RIGHT: the drawing pad ----------------
            Column(
                modifier = Modifier
                    .weight(1f)
                    .padding(8.dp),
            ) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.TopCenter,
                ) {
                    SketchCanvas(
                        sketch = sketch,
                        erasing = erasing,
                        brush = brush,
                        onStroke = { pts, erase ->
                            sketch = if (erase) {
                                sketch.eraseAlong(pts, ERASER_RADIUS)
                            } else {
                                sketch.addStroke(pts, brush)
                            }
                        },
                        modifier = Modifier.aspectRatio(1f, matchHeightConstraintsFirst = true),
                    )
                }
                val pending = sketch.unlabelledStrokes().size
                Text(
                    when {
                        listening -> "Listening… ${heard.ifBlank { "say what you drew" }}"
                        pending > 0 -> "$pending stroke${if (pending == 1) "" else "s"} waiting for a name — tap the mic and say it."
                        sketch.isEmpty -> "Draw a shape, then tap the mic and say what it is."
                        else -> "Draw the next thing, then name it."
                    },
                    modifier = Modifier.padding(top = 4.dp),
                )
                voiceStatus?.let { Text(it) }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                    Button(
                        onClick = ::onMicTapped,
                        colors = if (listening) {
                            ButtonDefaults.buttonColors(containerColor = Color(0xFFC62828))
                        } else {
                            ButtonDefaults.buttonColors()
                        },
                    ) { Text(if (listening) "■ Stop" else "🎤 Name it") }
                    Spacer(Modifier.width(8.dp))
                    OutlinedTextField(
                        value = typedLabel,
                        onValueChange = { typedLabel = it },
                        singleLine = true,
                        placeholder = { Text("or type: white pillars") },
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(4.dp))
                    OutlinedButton(
                        onClick = { applyLabel(typedLabel); if (sketch.unlabelledStrokes().isEmpty()) typedLabel = "" },
                        enabled = typedLabel.isNotBlank(),
                    ) { Text("Name") }
                }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                    if (!erasing) Button(onClick = {}) { Text("✏️ Pen") }
                    else OutlinedButton(onClick = { erasing = false }) { Text("✏️ Pen") }
                    Spacer(Modifier.width(4.dp))
                    if (erasing) Button(onClick = {}) { Text("Eraser") }
                    else OutlinedButton(onClick = { erasing = true }) { Text("Eraser") }
                    Spacer(Modifier.width(8.dp))
                    OutlinedButton(onClick = { changeBrush(1f / BRUSH_STEP) }, enabled = brush > MIN_BRUSH) { Text("−") }
                    Box(
                        modifier = Modifier.size(40.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        // Brush preview dot, at a scale that fits the box.
                        Box(
                            Modifier
                                .size((4f + 32f * (brush - MIN_BRUSH) / (MAX_BRUSH - MIN_BRUSH)).dp)
                                .background(Color(0xFF333333), CircleShape),
                        )
                    }
                    OutlinedButton(onClick = { changeBrush(BRUSH_STEP) }, enabled = brush < MAX_BRUSH) { Text("+") }
                    Spacer(Modifier.width(8.dp))
                    OutlinedButton(onClick = { sketch = sketch.undo() }, enabled = !sketch.isEmpty) { Text("Undo") }
                    Spacer(Modifier.width(4.dp))
                    OutlinedButton(onClick = { sketch = sketch.clear() }, enabled = !sketch.isEmpty) { Text("Clear") }
                }
                Text(
                    "Pen: double-press = eraser · squeeze = name it · slide = brush size" +
                        (PenInput.lastSeen?.let { "\nLast pen input: $it" } ?: "\nNo pen gesture received yet"),
                    modifier = Modifier.padding(top = 2.dp),
                )
                // Style: one row of toggles, scrolls sideways.
                Row(
                    modifier = Modifier
                        .padding(top = 4.dp)
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    for (style in SketchStyle.entries) {
                        if (style == sketch.style) {
                            Button(onClick = {}) { Text(style.title) }
                        } else {
                            OutlinedButton(onClick = { sketch = sketch.withStyle(style) }) { Text(style.title) }
                        }
                    }
                }
                // How closely the painting sticks to the lines.
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier.padding(top = 4.dp),
                ) {
                    Text("Follow lines:")
                    for (f in FollowLines.entries) {
                        if (f == sketch.follow) {
                            Button(onClick = {}) { Text(f.title) }
                        } else {
                            OutlinedButton(onClick = { sketch = sketch.withFollow(f) }) { Text(f.title) }
                        }
                    }
                }
                // Labels: one sideways-scrolling row so a long list can't
                // squeeze the canvas (it shrank to a stamp on the Pad).
                if (sketch.labels.isNotEmpty()) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .padding(top = 4.dp)
                            .horizontalScroll(rememberScrollState()),
                    ) {
                        for (label in sketch.labels) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier
                                    .padding(end = 6.dp)
                                    .border(1.dp, labelColor(label.colorIndex), CircleShape)
                                    .padding(start = 10.dp),
                            ) {
                                Box(
                                    Modifier
                                        .size(10.dp)
                                        .background(labelColor(label.colorIndex), CircleShape),
                                )
                                Spacer(Modifier.width(6.dp))
                                Text("${label.text} (${label.strokeIds.size})")
                                TextButton(onClick = { sketch = sketch.removeLabel(label.id) }) { Text("Unname") }
                                TextButton(onClick = { sketch = sketch.eraseLabel(label.id) }) { Text("Erase") }
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * The drawing surface. One finger / the pen draws; a second finger is
 * ignored (no accidental strokes from a resting hand's other finger).
 * Labelled strokes take their label's colour, unnamed ones are dark grey.
 */
@Composable
private fun SketchCanvas(
    sketch: Sketch,
    erasing: Boolean,
    brush: Float,
    onStroke: (points: List<SketchPoint>, erase: Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    var current by remember { mutableStateOf<List<SketchPoint>?>(null) }
    var currentErasing by remember { mutableStateOf(false) }
    val latestOnStroke by rememberUpdatedState(onStroke)
    val latestErasing by rememberUpdatedState(erasing)
    val textPaint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true
            textSize = 34f
            isFakeBoldText = true
        }
    }

    Canvas(
        modifier = modifier
            .background(Color.White)
            .border(1.dp, Color.Gray)
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown()
                    val w = size.width.toFloat().coerceAtLeast(1f)
                    val h = size.height.toFloat().coerceAtLeast(1f)
                    fun norm(o: Offset) = SketchPoint((o.x / w).coerceIn(0f, 1f), (o.y / h).coerceIn(0f, 1f))
                    val pts = mutableListOf(norm(down.position))
                    // Erase if the eraser tool is on, the pen's eraser end
                    // is used, or a pen side button is held while drawing.
                    val erase = latestErasing ||
                        down.type == PointerType.Eraser ||
                        currentEvent.buttons.isSecondaryPressed ||
                        currentEvent.buttons.isTertiaryPressed
                    if (down.type == PointerType.Eraser) PenInput.noteSeen("pen eraser end")
                    currentErasing = erase
                    down.consume()
                    current = pts.toList()
                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (!change.pressed) break
                        val p = norm(change.position)
                        val last = pts.last()
                        // Skip sub-pixel jitter; keeps strokes light.
                        if (kotlin.math.abs(p.x - last.x) + kotlin.math.abs(p.y - last.y) > 0.002f) {
                            pts.add(p)
                            current = pts.toList()
                        }
                        change.consume()
                    }
                    current = null
                    latestOnStroke(pts.toList(), erase)
                }
            },
    ) {
        val w = size.width
        val h = size.height
        fun styleFor(width: Float) =
            DrawStroke(width = (width * w).coerceAtLeast(1.5f), cap = StrokeCap.Round, join = StrokeJoin.Round)

        fun pathOf(points: List<SketchPoint>): Path = Path().apply {
            moveTo(points[0].x * w, points[0].y * h)
            for (i in 1 until points.size) lineTo(points[i].x * w, points[i].y * h)
        }

        for (stroke in sketch.strokes) {
            val label = sketch.labelOf(stroke.id)
            val color = label?.let { labelColor(it.colorIndex) } ?: Color(0xFF333333)
            if (stroke.points.size == 1) {
                drawCircle(
                    color,
                    radius = (stroke.width * w / 2f).coerceAtLeast(2f),
                    center = Offset(stroke.points[0].x * w, stroke.points[0].y * h),
                )
            } else {
                drawPath(pathOf(stroke.points), color, style = styleFor(stroke.width))
            }
        }
        current?.let { pts ->
            if (pts.size > 1) {
                if (currentErasing) {
                    drawPath(pathOf(pts), Color(0x55E53935), style = styleFor(ERASER_RADIUS * 2f))
                } else {
                    drawPath(pathOf(pts), Color(0xFF333333), style = styleFor(brush))
                }
            }
        }
        // Label names above their strokes.
        for (label in sketch.labels) {
            val b = sketch.bounds(label.strokeIds) ?: continue
            textPaint.color = labelColor(label.colorIndex).toArgb()
            val y = (b[1] * h - 8f).coerceAtLeast(textPaint.textSize)
            drawContext.canvas.nativeCanvas.drawText(label.text, b[0] * w, y, textPaint)
        }
    }
}

private val LABEL_COLORS = listOf(
    Color(0xFF1E88E5), Color(0xFFE53935), Color(0xFF43A047), Color(0xFF8E24AA),
    Color(0xFFFB8C00), Color(0xFF00897B), Color(0xFF6D4C41), Color(0xFFD81B60),
)

private fun labelColor(index: Int): Color = LABEL_COLORS[index.mod(LABEL_COLORS.size)]

private const val AUTO_REPAINT_DELAY_MS = 900L

/** Brush size changes by this factor per pen slide / +/− tap. */
private const val BRUSH_STEP = 1.3f

/** Eraser reach, as a fraction of the canvas side. */
private const val ERASER_RADIUS = 0.02f
