package com.chao.scenbox.ui

import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.OpenInFull
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.project.Projects
import kotlin.math.roundToInt

/** Keyboard state shared with the canvases (space = pan, set in MainActivity). */
object KeyState {
    var spaceDown by mutableStateOf(false)
}

/** The workspace colour around the canvas (Affinity's grey pasteboard). */
val WorkspaceColor: Color @Composable get() =
    if (MaterialTheme.colorScheme.background.red < .5f) Color(0xFF1E1E22) else Color(0xFFD9D9DE)

// ---------------------------------------------------------------- dock

/** Drag handle on the dock's left edge: drag to resize, tap the chevron to collapse. */
@Composable
fun DockResizeHandle(width: Dp, onWidth: (Dp) -> Unit) {
    val density = LocalDensity.current
    Box(
        modifier = Modifier
            .fillMaxHeight()
            .width(14.dp)
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .pointerInput(Unit) {
                var w = width
                detectDragGestures(onDragStart = { w = width }) { change, drag ->
                    change.consume()
                    w = (w - with(density) { drag.x.toDp() }).coerceIn(200.dp, 560.dp)
                    onWidth(w)
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.width(4.dp).height(48.dp).background(Color.Gray.copy(alpha = .5f), RoundedCornerShape(2.dp)))
    }
}

// ---------------------------------------------------------------- floating window

/**
 * A small window floating over the workspace (the AI picture): drag the
 * title bar to move it, drag the corner to resize, chevron to fold it to
 * just the title bar, ⤢ to swap it with the main view.
 */
@Composable
fun BoxScope.FloatingWindow(
    title: String,
    image: ImageBitmap?,
    offset: IntOffset,
    side: Dp,
    folded: Boolean,
    onMove: (IntOffset) -> Unit,
    onResize: (Dp) -> Unit,
    onFold: () -> Unit,
    onSwap: (() -> Unit)? = null,
    footer: String = "",
) {
    val density = LocalDensity.current
    Column(
        modifier = Modifier
            .offset { offset }
            .width(side)
            .shadow(8.dp, RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(10.dp)),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .height(34.dp)
                .pointerInput(Unit) {
                    var o = offset
                    detectDragGestures(onDragStart = { o = offset }) { change, drag ->
                        change.consume()
                        o = IntOffset(o.x + drag.x.roundToInt(), o.y + drag.y.roundToInt())
                        onMove(o)
                    }
                }
                .padding(start = 10.dp),
        ) {
            Text(title, fontSize = 13.sp, modifier = Modifier.weight(1f), maxLines = 1)
            if (onSwap != null) {
                Icon(Icons.Outlined.OpenInFull, "Swap with the main view", Modifier.size(32.dp).clickable { onSwap() }.padding(6.dp))
            }
            Icon(if (folded) Icons.Outlined.ExpandMore else Icons.Outlined.ExpandLess, if (folded) "Show" else "Fold",
                Modifier.size(32.dp).clickable { onFold() }.padding(6.dp))
        }
        if (!folded) {
            Box {
                if (image != null) {
                    Image(image, title, Modifier.size(side))
                } else {
                    Box(Modifier.size(side).background(Color.Gray.copy(alpha = .15f)))
                }
                // Resize grip, bottom-right corner.
                Box(
                    Modifier
                        .align(Alignment.BottomEnd)
                        .size(28.dp)
                        .background(Color.Black.copy(alpha = .25f), RoundedCornerShape(topStart = 8.dp))
                        .pointerInput(Unit) {
                            var s = side
                            detectDragGestures(onDragStart = { s = side }) { change, drag ->
                                change.consume()
                                s = (s + with(density) { ((drag.x + drag.y) / 2f).toDp() }).coerceIn(160.dp, 1400.dp)
                                onResize(s)
                            }
                        },
                )
            }
            if (footer.isNotBlank()) {
                Text(footer, fontSize = 11.sp, maxLines = 1, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp))
            }
        }
    }
}

// ---------------------------------------------------------------- save / open

@Composable
fun SaveDialog(initialName: String, onSave: (String) -> Unit, onDismiss: () -> Unit) {
    var name by remember { mutableStateOf(initialName) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Save project") },
        text = {
            Column {
                OutlinedTextField(name, { name = it }, singleLine = true, label = { Text("Name") })
                Hint("Saving with an existing name replaces it.")
            }
        },
        confirmButton = { Button({ onSave(name) }, enabled = name.isNotBlank()) { Text("Save") } },
        dismissButton = { TextButton(onDismiss) { Text("Cancel") } },
    )
}

@Composable
fun OpenDialog(kind: Projects.Kind, onOpen: (Projects.Entry) -> Unit, onDismiss: () -> Unit) {
    val context = LocalContext.current
    val entries = remember { Projects.list(context).filter { it.kind == kind } }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (kind == Projects.Kind.PAINT) "Open painting" else "Open 3D scene") },
        text = {
            Column(Modifier.heightIn(max = 520.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (entries.isEmpty()) Hint("Nothing saved yet. Saved work goes to ${Projects.root(context).path}")
                for (e in entries) {
                    val thumb = remember(e.dir) {
                        runCatching { android.graphics.BitmapFactory.decodeFile(e.thumb.path)?.asImageBitmap() }.getOrNull()
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.fillMaxWidth().clickable { onOpen(e) }.padding(4.dp),
                    ) {
                        if (thumb != null) Image(thumb, e.name, Modifier.size(56.dp).border(1.dp, Color.Gray))
                        else Box(Modifier.size(56.dp).border(1.dp, Color.Gray))
                        Spacer(Modifier.width(10.dp))
                        Column {
                            Text(e.name, fontSize = 15.sp)
                            Text(java.text.DateFormat.getDateTimeInstance().format(java.util.Date(e.modified)), fontSize = 12.sp,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onDismiss) { Text("Close") } },
    )
}

// ---------------------------------------------------------------- models

/**
 * Setup → Models: allow reading model folders where they are, see what was
 * found, pick which bundle to use when there are several of a kind.
 * [onChanged] is called after a rescan or a new pick, to reload engines.
 */
@Composable
fun ModelsSetupPanel(onChanged: () -> Unit, onImportCopy: (() -> Unit)? = null) {
    val context = LocalContext.current
    var tick by remember { mutableStateOf(0) }
    val found = remember(tick) { ModelManager.scan(context, force = tick > 0) }
    val access = ModelManager.hasAllFilesAccess()
    SectionTitle("Models")
    if (!access) {
        Hint("Allow \"All files access\" so the app can read your model folders straight from Downloads (no copying), " +
            "and keep projects in /AiAmPainter.")
        Button({
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val i = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:${context.packageName}"))
                runCatching { context.startActivity(i) }.onFailure {
                    context.startActivity(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
                }
            }
        }) { Text("Allow file access") }
    } else {
        Hint("Searching Downloads, Documents and ${ModelManager.userModelsDir().path} (drop other models there).")
    }
    OutlinedButton({ tick++; onChanged() }) { Text("Search again") }
    val kinds = listOf(
        ModelManager.SDXS_ID to "Live preview (SDXS)",
        ModelManager.SD_ID to "Painter (Stable Diffusion 1.5)",
        ModelManager.CN_ID to "Shape follower (ControlNet)",
    )
    for ((kind, title) in kinds) {
        SectionTitle(title)
        val mine = found.filter { it.kind == kind }
        if (mine.isEmpty()) {
            Hint("Not found.")
            continue
        }
        val used = ModelManager.bundleDir(context, kind).canonicalPath
        for (b in mine) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                RadioButton(
                    selected = b.dir.canonicalPath == used,
                    onClick = { ModelManager.select(context, kind, b.dir); tick++; onChanged() },
                    enabled = b.complete,
                )
                Column {
                    Text(b.dir.name, fontSize = 13.sp)
                    Text(
                        b.dir.parentFile?.path.orEmpty() + if (!b.complete) " · missing ${b.missing.joinToString()}" else "",
                        fontSize = 11.sp, color = if (b.complete) MaterialTheme.colorScheme.onSurfaceVariant else Color(0xFFC62828),
                    )
                }
            }
        }
    }
    if (onImportCopy != null) {
        SectionTitle("Or copy into the app")
        Hint("Only needed without file access.")
        OutlinedButton(onImportCopy) { Text("Import a folder…") }
    }
}

/** Small helper: thumbnail of a bitmap for saving. */
fun Bitmap.square(): Bitmap = if (width == height) this else Bitmap.createScaledBitmap(this, minOf(width, height), minOf(width, height), true)
