@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package com.chao.scenbox.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PlainTooltip
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TooltipBox
import androidx.compose.material3.TooltipDefaults
import androidx.compose.material3.rememberTooltipState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * The shared "studio" frame for both modes, modelled on the old Affinity
 * apps (2026-12-11, Chao's pick):
 *
 *   ┌ top bar: personas (Paint / 3D) │ context toolbar for the tool │ dock tabs ┐
 *   │ tool rail │        main area (canvas + AI picture)        │ studio dock │
 *
 * Icons instead of words; long-press any icon for its name (Android's
 * touch tooltip). The "?" button shows every icon's name for a moment.
 */

/** When true, icon buttons show their names under the icon ("?" button). */
val LocalShowLabels = compositionLocalOf { false }

private val Accent = Color(0xFF7E57C2)

/** An icon tool button with a long-press tooltip; [selected] draws it highlighted. */
@Composable
fun ToolIcon(
    icon: ImageVector,
    name: String,
    onClick: () -> Unit,
    selected: Boolean = false,
    enabled: Boolean = true,
    tint: Color = Color.Unspecified,
) {
    TooltipBox(
        positionProvider = TooltipDefaults.rememberPlainTooltipPositionProvider(),
        tooltip = { PlainTooltip { Text(name) } },
        state = rememberTooltipState(),
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            IconButton(
                onClick = onClick,
                enabled = enabled,
                modifier = Modifier
                    .size(44.dp)
                    .background(if (selected) Accent.copy(alpha = .22f) else Color.Transparent, RoundedCornerShape(10.dp)),
            ) {
                Icon(
                    icon, contentDescription = name,
                    tint = when {
                        !enabled -> Color.Gray.copy(alpha = .4f)
                        selected -> Accent
                        tint != Color.Unspecified -> tint
                        else -> MaterialTheme.colorScheme.onSurface
                    },
                )
            }
            if (LocalShowLabels.current) {
                Text(name, fontSize = 10.sp, maxLines = 1, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

/** The thin top bar: personas left, the tool's context controls in the middle, dock/menus right. */
@Composable
fun StudioTopBar(
    personas: @Composable RowScope.() -> Unit,
    context: @Composable RowScope.() -> Unit,
    end: @Composable RowScope.() -> Unit,
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .height(56.dp)
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .padding(horizontal = 6.dp),
    ) {
        personas()
        Divider()
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier.weight(1f).horizontalScroll(rememberScrollState()),
            content = context,
        )
        Divider()
        end()
    }
}

@Composable
private fun Divider() {
    Box(Modifier.padding(horizontal = 6.dp).width(1.dp).height(28.dp).background(Color.Gray.copy(alpha = .3f)))
}

/** The slim icon column on the left. */
@Composable
fun ToolRail(content: @Composable ColumnScope.() -> Unit) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(2.dp),
        modifier = Modifier
            .fillMaxHeight()
            .width(if (LocalShowLabels.current) 76.dp else 56.dp)
            .background(MaterialTheme.colorScheme.surfaceContainerLow)
            .verticalScroll(rememberScrollState())
            .padding(vertical = 6.dp),
        content = content,
    )
}

/** The right-hand dock: tab icons on top, the open panel below. Collapsed = hidden. */
@Composable
fun StudioDock(
    tabs: List<Pair<ImageVector, String>>,
    selected: Int,
    onSelect: (Int) -> Unit,
    width: androidx.compose.ui.unit.Dp = 280.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxHeight()
            .width(width)
            .background(MaterialTheme.colorScheme.surfaceContainerLow),
    ) {
        Row(Modifier.fillMaxWidth().padding(4.dp), horizontalArrangement = Arrangement.spacedBy(2.dp)) {
            tabs.forEachIndexed { i, (icon, name) ->
                ToolIcon(icon, name, onClick = { onSelect(i) }, selected = i == selected)
            }
        }
        Column(
            modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 10.dp, vertical = 4.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
            content = content,
        )
    }
}

/** A compact labelled slider for the context bar and the dock. */
@Composable
fun MiniSlider(
    label: String,
    value: Float,
    onChange: (Float) -> Unit,
    range: ClosedFloatingPointRange<Float> = 0f..1f,
    width: Int = 140,
    valueText: String? = null,
) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = onChange,
            valueRange = range,
            modifier = Modifier.width(width.dp).height(32.dp).padding(horizontal = 4.dp),
        )
        if (valueText != null) Text(valueText, fontSize = 12.sp)
    }
}

@Composable
fun SectionTitle(text: String) {
    Text(text, style = MaterialTheme.typography.labelLarge, modifier = Modifier.padding(top = 6.dp))
}

@Composable
fun Hint(text: String) {
    Text(text, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

/** A rounded card to frame the canvas / AI picture. */
fun Modifier.studioFrame(): Modifier = this
    .border(1.dp, Color.Gray.copy(alpha = .35f), RoundedCornerShape(6.dp))

@Composable
fun Gap(w: Int = 8) = Spacer(Modifier.width(w.dp))

/** Material's old icon set has no eraser; a simple one drawn to match. */
val EraserIcon: ImageVector by lazy {
    ImageVector.Builder("Eraser", 24.dp, 24.dp, 24f, 24f).apply {
        path(
            fill = null, stroke = SolidColor(Color.Black), strokeLineWidth = 1.8f,
            strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round, pathFillType = PathFillType.NonZero,
        ) {
            moveTo(15.5f, 4.5f); lineTo(20.5f, 9.5f); lineTo(11f, 19f); lineTo(6f, 19f)
            lineTo(3.5f, 16.5f); lineTo(15.5f, 4.5f); close()
            moveTo(9f, 11f); lineTo(14f, 16f)
            moveTo(11f, 19f); lineTo(20f, 19f)
        }
    }.build()
}

/** Line icons for the 3D shapes (Material has none that read as these). */
private fun lineIcon(name: String, block: androidx.compose.ui.graphics.vector.PathBuilder.() -> Unit): ImageVector =
    ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).apply {
        path(fill = null, stroke = SolidColor(Color.Black), strokeLineWidth = 1.7f,
            strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round, pathBuilder = block)
    }.build()

val BoxIcon: ImageVector by lazy {
    lineIcon("Box") {
        moveTo(4f, 8f); lineTo(12f, 4f); lineTo(20f, 8f); lineTo(20f, 16f); lineTo(12f, 20f); lineTo(4f, 16f); close()
        moveTo(4f, 8f); lineTo(12f, 12f); lineTo(20f, 8f); moveTo(12f, 12f); lineTo(12f, 20f)
    }
}
val CylinderIcon: ImageVector by lazy {
    lineIcon("Cylinder") {
        moveTo(5f, 6f); arcTo(7f, 2.5f, 0f, false, false, 19f, 6f); arcTo(7f, 2.5f, 0f, false, false, 5f, 6f)
        lineTo(5f, 18f); arcTo(7f, 2.5f, 0f, false, false, 19f, 18f); lineTo(19f, 6f)
    }
}
val SphereIcon: ImageVector by lazy {
    lineIcon("Sphere") {
        moveTo(3f, 12f); arcTo(9f, 9f, 0f, true, true, 21f, 12f); arcTo(9f, 9f, 0f, true, true, 3f, 12f)
        moveTo(3f, 12f); arcTo(9f, 3f, 0f, false, false, 21f, 12f)
    }
}
val ConeIcon: ImageVector by lazy {
    lineIcon("Cone") {
        moveTo(12f, 3f); lineTo(4f, 18f); arcTo(8f, 2.5f, 0f, false, false, 20f, 18f); lineTo(12f, 3f)
    }
}
val PyramidIcon: ImageVector by lazy {
    lineIcon("Pyramid") {
        moveTo(12f, 3f); lineTo(3f, 17f); lineTo(10f, 21f); lineTo(21f, 16f); close(); moveTo(12f, 3f); lineTo(10f, 21f)
    }
}
