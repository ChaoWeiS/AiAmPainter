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
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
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
    // Focus, blur and which layer is selected don't change the picture the AI
    // paints (depth of field is applied afterwards), so they don't restart it.
    val paintKey = sketch.copy(focusLayerId = null, blur = 0f, activeLayerId = 0L)
    LaunchedEffect(paintKey, engineReady) {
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

    // Current paint colour; naming applies to it ("blue = water").
    var currentColor by remember { mutableStateOf(PALETTE[0]) }

    fun applyLabel(text: String) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        sketch = sketch.nameColor(currentColor, clean)
        // Move to the next unnamed colour, so the next thing you paint
        // gets its own key (the old flow: draw, name, draw the next).
        val next = PALETTE.firstOrNull { it !in sketch.colorNames }
        voiceStatus = "This colour = \"$clean\"" +
            if (next != null) " · switched to a new colour for the next thing" else ""
        if (next != null) currentColor = next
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
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) startListening() else micPermission.launch(Manifest.permission.RECORD_AUDIO)
    }

    // --- Pen tools: pen / eraser, brush size, Xiaomi pen gestures --------
    var erasing by remember { mutableStateOf(false) }
    var moving by remember { mutableStateOf(false) }
    var brush by remember { mutableStateOf(DEFAULT_BRUSH) }
    fun changeBrush(factor: Float) {
        brush = (brush * factor).coerceIn(MIN_BRUSH, MAX_BRUSH)
        erasing = false
    }
    LaunchedEffect(Unit) {
        PenInput.gestures.collect { gesture ->
            when (gesture) {
                PenGesture.DOUBLE_TAP, PenGesture.TOGGLE_ERASER -> { erasing = !erasing; moving = false }
                PenGesture.SQUEEZE -> onMicTapped()
                PenGesture.SLIDE_UP -> changeBrush(BRUSH_STEP)
                PenGesture.SLIDE_DOWN -> changeBrush(1f / BRUSH_STEP)
            }
        }
    }

    // What the AI "sees" right now: the squinted painting (shown when
    // there's no AI painting yet). Cheap — two rescales.
    val hintPreview: Bitmap = remember(sketch) { SketchConditioning.renderSquint(sketch) }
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
                val rawPainting = pipelineState.preview
                // Depth of field from the layers, applied off the main thread.
                val dofKey = Triple(rawPainting, sketch.focusLayerId, sketch.blur)
                val painting by produceState<Bitmap?>(rawPainting, dofKey, sketch.layers, sketch.strokes) {
                    val img = rawPainting
                    value = if (img == null || sketch.focusLayerId == null) img else {
                        val s = sketch
                        withContext(Dispatchers.Default) { DepthOfField.apply(img, s) }
                    }
                }
                Image(
                    bitmap = (painting ?: hintPreview).asImageBitmap(),
                    contentDescription = if (painting != null) "AI painting" else "Your painting as the AI reads it",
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
                        "No painting yet — this is your painting the way the AI reads it (squinted: big shapes and colours only)."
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
                        moving = moving,
                        onTransform = { dx, dy, f -> sketch = sketch.transformActive(dx, dy, f) },
                        brush = brush,
                        color = currentColor,
                        onStroke = { pts, erase ->
                            sketch = if (erase) {
                                sketch.eraseAlong(pts, maxOf(ERASER_RADIUS, brush / 2f))
                            } else {
                                sketch.addStroke(pts, brush, currentColor)
                            }
                        },
                        modifier = Modifier.aspectRatio(1f, matchHeightConstraintsFirst = true),
                    )
                }
                val currentName = sketch.nameOf(currentColor)
                Text(
                    when {
                        listening -> "Listening… ${heard.ifBlank { "say what this colour is" }}"
                        moving -> "Move: drag to move \"${sketch.activeLayer.name}\", pinch to resize it"
                        currentName != null -> "Painting: $currentName on \"${sketch.activeLayer.name}\""
                        sketch.isEmpty -> "Pick a colour, block in a shape with a big brush, then tap the mic and say what it is."
                        else -> "This colour has no name yet — tap the mic and say what it is (e.g. \"water\")."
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
                        placeholder = { Text("or type what this colour is") },
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(4.dp))
                    OutlinedButton(
                        onClick = { applyLabel(typedLabel); typedLabel = "" },
                        enabled = typedLabel.isNotBlank(),
                    ) { Text("Name") }
                }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                    if (!erasing && !moving) Button(onClick = {}) { Text("✏️ Pen") }
                    else OutlinedButton(onClick = { erasing = false; moving = false }) { Text("✏️ Pen") }
                    Spacer(Modifier.width(4.dp))
                    if (erasing) Button(onClick = {}) { Text("Eraser") }
                    else OutlinedButton(onClick = { erasing = true; moving = false }) { Text("Eraser") }
                    Spacer(Modifier.width(4.dp))
                    if (moving) Button(onClick = {}) { Text("✥ Move") }
                    else OutlinedButton(onClick = { moving = true; erasing = false }) { Text("✥ Move") }
                    Spacer(Modifier.width(8.dp))
                    // Brush size: log scale from pen line to big block brush.
                    Box(Modifier.size(36.dp), contentAlignment = Alignment.Center) {
                        Box(
                            Modifier
                                .size((3f + 30f * brushFraction(brush)).dp)
                                .background(Color(currentColor), CircleShape)
                                .border(1.dp, Color.Gray, CircleShape),
                        )
                    }
                    Slider(
                        value = brushFraction(brush),
                        onValueChange = { brush = brushFromFraction(it); erasing = false; moving = false },
                        modifier = Modifier.width(160.dp),
                    )
                    Spacer(Modifier.width(8.dp))
                    OutlinedButton(onClick = { sketch = sketch.undo() }, enabled = !sketch.isEmpty) { Text("Undo") }
                    Spacer(Modifier.width(4.dp))
                    OutlinedButton(onClick = { sketch = sketch.clear() }, enabled = !sketch.isEmpty) { Text("Clear") }
                }
                // Palette: each colour is a key once named.
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .padding(top = 4.dp)
                        .horizontalScroll(rememberScrollState()),
                ) {
                    for (c in PALETTE) {
                        val selected = c == currentColor && !erasing
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Box(
                                Modifier
                                    .size(if (selected) 34.dp else 28.dp)
                                    .background(Color(c), CircleShape)
                                    .border(
                                        if (selected) 3.dp else 1.dp,
                                        if (selected) Color(0xFF7E57C2) else Color.Gray,
                                        CircleShape,
                                    )
                                    .pointerInput(c) {
                                        awaitEachGesture {
                                            awaitFirstDown().consume()
                                            currentColor = c
                                            erasing = false
                                            moving = false
                                        }
                                    },
                            )
                            Text(
                                (sketch.nameOf(c) ?: "").take(8),
                                style = androidx.compose.material3.MaterialTheme.typography.labelSmall,
                            )
                        }
                    }
                }
                Text(
                    "Pen: double-press = eraser · squeeze = name this colour · slide = brush size" +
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
                                    .border(1.dp, Color(label.color), CircleShape)
                                    .padding(start = 10.dp),
                            ) {
                                Box(
                                    Modifier
                                        .size(10.dp)
                                        .background(Color(label.color), CircleShape),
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
            // ---------------- FAR RIGHT: layers ----------------
            LayersPanel(
                sketch = sketch,
                onChange = { sketch = it },
                modifier = Modifier.width(240.dp).padding(8.dp),
            )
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
    moving: Boolean,
    onTransform: (dx: Float, dy: Float, scale: Float) -> Unit,
    brush: Float,
    color: Int,
    onStroke: (points: List<SketchPoint>, erase: Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    var current by remember { mutableStateOf<List<SketchPoint>?>(null) }
    var currentErasing by remember { mutableStateOf(false) }
    val latestOnStroke by rememberUpdatedState(onStroke)
    val latestErasing by rememberUpdatedState(erasing)
    val latestMoving by rememberUpdatedState(moving)
    val latestOnTransform by rememberUpdatedState(onTransform)
    val textPaint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true
            textSize = 34f
            isFakeBoldText = true
            setShadowLayer(6f, 0f, 0f, android.graphics.Color.WHITE)
        }
    }

    Canvas(
        modifier = modifier
            .background(Color(SketchConditioning.PAPER))
            .border(1.dp, Color.Gray)
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown()
                    val w = size.width.toFloat().coerceAtLeast(1f)
                    val h = size.height.toFloat().coerceAtLeast(1f)
                    if (latestMoving) {
                        // Move tool: one finger/pen drags the layer, two fingers pinch to resize.
                        down.consume()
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
                                pinching = true
                                prevDist = d
                            } else if (!pinching) {
                                val p = pressed[0].position
                                latestOnTransform((p.x - prev.x) / w, (p.y - prev.y) / h, 1f)
                                prev = p
                            }
                            event.changes.forEach { it.consume() }
                        }
                        return@awaitEachGesture
                    }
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

        for (stroke in sketch.visibleStrokes()) {
            val color = Color(stroke.color)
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
                    drawPath(pathOf(pts), Color(0x55E53935), style = styleFor(maxOf(ERASER_RADIUS * 2f, brush)))
                } else {
                    drawPath(pathOf(pts), Color(color), style = styleFor(brush))
                }
            }
        }
        // Label names above their strokes.
        for (label in sketch.labels) {
            val b = sketch.bounds(label.strokeIds) ?: continue
            // Name in dark text with a light halo so it reads on any colour.
            textPaint.color = android.graphics.Color.BLACK
            val y = (b[1] * h - 8f).coerceAtLeast(textPaint.textSize)
            drawContext.canvas.nativeCanvas.drawText(label.text, b[0] * w, y, textPaint)
        }
    }
}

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
).map { it.toInt() }

/** Brush width <-> slider position (0..1), log scale: pen line .. big block. */
private fun brushFraction(width: Float): Float =
    (kotlin.math.ln(width / MIN_BRUSH) / kotlin.math.ln(MAX_BRUSH / MIN_BRUSH)).coerceIn(0f, 1f)

private fun brushFromFraction(f: Float): Float =
    (MIN_BRUSH * kotlin.math.exp(f * kotlin.math.ln(MAX_BRUSH / MIN_BRUSH))).coerceIn(MIN_BRUSH, MAX_BRUSH)

private const val AUTO_REPAINT_DELAY_MS = 900L

/** Brush size changes by this factor per pen slide / +/− tap. */
private const val BRUSH_STEP = 1.3f

/** Eraser reach, as a fraction of the canvas side. */
private const val ERASER_RADIUS = 0.02f


/**
 * Layers, like Photoshop / Procreate (2026-12-11). Top of the list is the
 * foreground, bottom the background; you paint on the highlighted layer.
 * Depth follows the order: it decides what covers what, adds "in the
 * foreground / background" to the prompt, and drives the depth of field
 * around the focus layer (◎).
 */
@Composable
private fun LayersPanel(sketch: Sketch, onChange: (Sketch) -> Unit, modifier: Modifier = Modifier) {
    val active = sketch.activeLayer
    var nameDraft by remember(active.id) { mutableStateOf(active.name) }
    Column(modifier = modifier.verticalScroll(rememberScrollState())) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Layers", style = androidx.compose.material3.MaterialTheme.typography.titleMedium)
            Spacer(Modifier.weight(1f))
            OutlinedButton(onClick = { onChange(sketch.addLayer()) }) { Text("+ New") }
        }
        Text("▲ Foreground", color = Color.Gray, style = androidx.compose.material3.MaterialTheme.typography.labelSmall)
        for (layer in sketch.layers.reversed()) {
            val selected = layer.id == active.id
            val thumb = remember(layer, sketch.strokes) { SketchConditioning.renderLayerThumb(sketch, layer.id, 64) }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 2.dp)
                    .background(if (selected) Color(0x337E57C2) else Color.Transparent)
                    .border(1.dp, if (selected) Color(0xFF7E57C2) else Color(0x22000000))
                    .pointerInput(layer.id) {
                        awaitEachGesture { awaitFirstDown(); onChange(sketch.selectLayer(layer.id)) }
                    }
                    .padding(4.dp),
            ) {
                TextButton(
                    onClick = { onChange(sketch.updateLayer(layer.id) { it.copy(visible = !it.visible) }) },
                    modifier = Modifier.width(40.dp),
                ) { Text(if (layer.visible) "👁" else "–") }
                Image(
                    bitmap = thumb.asImageBitmap(),
                    contentDescription = layer.name,
                    modifier = Modifier.size(40.dp).border(1.dp, Color.Gray),
                )
                Text(
                    layer.name,
                    maxLines = 1,
                    modifier = Modifier.weight(1f).padding(start = 6.dp),
                    color = if (layer.visible) Color.Unspecified else Color.Gray,
                )
                TextButton(
                    onClick = { onChange(sketch.toggleFocus(layer.id)) },
                    modifier = Modifier.width(40.dp),
                ) { Text(if (sketch.focusLayerId == layer.id) "◉" else "◎", color = if (sketch.focusLayerId == layer.id) Color(0xFF7E57C2) else Color.Gray) }
            }
        }
        Text("▼ Background", color = Color.Gray, style = androidx.compose.material3.MaterialTheme.typography.labelSmall)

        // The selected layer
        Text("Selected layer", style = androidx.compose.material3.MaterialTheme.typography.labelLarge,
            modifier = Modifier.padding(top = 10.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(
                value = nameDraft,
                onValueChange = { nameDraft = it },
                singleLine = true,
                modifier = Modifier.weight(1f),
            )
            TextButton(onClick = { onChange(sketch.renameLayer(active.id, nameDraft)) },
                enabled = nameDraft.isNotBlank() && nameDraft != active.name) { Text("Name") }
        }
        Text("Opacity ${(active.opacity * 100).toInt()}%", style = androidx.compose.material3.MaterialTheme.typography.labelSmall)
        Slider(value = active.opacity, onValueChange = { v -> onChange(sketch.updateLayer(active.id) { it.copy(opacity = v) }) })
        Row {
            OutlinedButton(onClick = { onChange(sketch.moveLayer(active.id, +1)) },
                enabled = sketch.depthRank(active.id) < sketch.layers.size - 1) { Text("▲ Forward") }
            Spacer(Modifier.width(4.dp))
            OutlinedButton(onClick = { onChange(sketch.moveLayer(active.id, -1)) },
                enabled = sketch.depthRank(active.id) > 0) { Text("▼ Back") }
        }
        Row {
            TextButton(onClick = { onChange(sketch.duplicateLayer(active.id)) }) { Text("Duplicate") }
            TextButton(onClick = { onChange(sketch.mergeDown(active.id)) }, enabled = sketch.depthRank(active.id) > 0) { Text("Merge down") }
        }
        Row {
            TextButton(onClick = { onChange(sketch.updateLayer(active.id) { it.copy(dx = 0f, dy = 0f, scale = 1f) }) }) { Text("Reset move") }
            TextButton(onClick = { onChange(sketch.deleteLayer(active.id)) }) { Text("Delete", color = Color(0xFFC62828)) }
        }

        // Depth of field
        Text("Depth of field", style = androidx.compose.material3.MaterialTheme.typography.labelLarge,
            modifier = Modifier.padding(top = 10.dp))
        Text(
            if (sketch.focusLayerId == null) "Tap ◎ on a layer to focus on it; the others blur by how far they are from it."
            else "Focus: \"${sketch.layers.firstOrNull { it.id == sketch.focusLayerId }?.name}\" · blur ${(sketch.blur * 100).toInt()}%",
            style = androidx.compose.material3.MaterialTheme.typography.labelSmall,
        )
        Slider(value = sketch.blur, onValueChange = { onChange(sketch.withBlur(it)) }, enabled = sketch.focusLayerId != null)
    }
}
