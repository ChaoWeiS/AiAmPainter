package com.chao.scenbox.sketch

/**
 * The painting model — Chao's idea, refined (2026-12-02):
 *
 *   Paint rough COLOUR BLOCKS like a digital artist's first pass, with
 *   big brushes. Each colour is a key: say "blue is water", "white is
 *   pillars", and everything painted in that colour means that thing.
 *   The AI then reads the broad feel (a squinted, shrunk version — the
 *   artist's thumbnail trick) rather than every edge.
 *
 * So a sketch is strokes (each with a colour and width) plus a colour ->
 * name map. Unnamed colours still shape the picture, they just carry no
 * words.
 *
 * Coordinates are normalised 0..1 (x right, y down) on a square canvas,
 * so the sketch maps 1:1 onto the 512x512 hint whatever the screen size.
 * Everything is immutable: each edit returns a new Sketch, which makes
 * it safe to hand a snapshot to the generation thread.
 */
data class SketchPoint(val x: Float, val y: Float)

/**
 * [width] is the brush width as a fraction of the canvas side, so it
 * looks the same on screen and in the 512px hint. [color] is ARGB.
 */
data class Stroke(
    val id: Long,
    val points: List<SketchPoint>,
    val width: Float = DEFAULT_BRUSH,
    val color: Int = INK,
    /** The layer it was painted on; points are in that layer's own coordinates. */
    val layerId: Long = 1L,
)

/**
 * A layer, like in Photoshop / Procreate (2026-12-11). The list order is
 * the depth order: first = furthest back, last = nearest. Nearer layers
 * cover the ones behind (so the AI's outlines show the overlaps), carry
 * "in the foreground / background" into the prompt, and drive the depth
 * of field: layers far from the focus layer are blurred, near ones more
 * (like a real lens) — "peek through a cave with out-of-focus flowers".
 *
 * [dx], [dy] move the whole layer (canvas fractions), [scale] grows it
 * about the canvas centre; strokes keep their own coordinates, so the
 * Move tool never rewrites them.
 */
data class SketchLayer(
    val id: Long,
    val name: String,
    val visible: Boolean = true,
    val opacity: Float = 1f,
    val dx: Float = 0f,
    val dy: Float = 0f,
    val scale: Float = 1f,
) {
    fun toWorld(p: SketchPoint) = SketchPoint((p.x - .5f) * scale + .5f + dx, (p.y - .5f) * scale + .5f + dy)
    fun toLocal(p: SketchPoint) = SketchPoint((p.x - .5f - dx) / scale + .5f, (p.y - .5f - dy) / scale + .5f)

    /** Default names ("Layer 3") don't go into the prompt. */
    val hasRealName: Boolean get() = !name.matches(Regex("Layer \\d+"))
}

/** Brush widths, as a fraction of the canvas side: pen line .. big block brush. */
const val DEFAULT_BRUSH = 0.04f
const val MIN_BRUSH = 0.003f
const val MAX_BRUSH = 0.25f

/** Default pen colour (dark grey). */
const val INK: Int = 0xFF333333.toInt()

/** A named colour and the strokes painted in it. [id] is the colour as a Long. */
data class SketchLabel(
    val id: Long,
    val text: String,
    val strokeIds: Set<Long>,
    val color: Int,
)

/** Painting style chips. `prompt` is what the AI reads. */
enum class SketchStyle(val title: String, val prompt: String) {
    // Chao's reference video (2026-12-02): cinematic xianxia — sea of
    // clouds, waterfalls off cliffs, tiered pagodas, white hanfu, cool
    // silver-blue light with warm amber lanterns, mist, snow, cranes.
    CELESTIAL(
        "Celestial",
        "cinematic xianxia celestial realm, sea of clouds, waterfalls, ancient chinese pagodas, " +
            "flowing white hanfu, amber lanterns, cool blue mist, volumetric light, photorealistic",
    ),
    PAINTING("Painting", "detailed digital painting, soft natural light"),
    INK_MIST("Ink & mist", "soft ink and mist, muted colours, dreamlike"),
    GOLDEN_HOUR("Golden hour", "golden hour, warm low sun, long soft shadows"),
    MOONLIT("Moonlit", "moonlit blue night, cool light, glowing lanterns"),
    PHOTO("Photo", "photorealistic, cinematic lighting"),
}

/** How closely the painting follows the drawn lines (ControlNet strength / end). */
enum class FollowLines(val title: String, val strength: Float, val end: Float) {
    LOOSE("Loose", 0.45f, 0.4f),
    BALANCED("Balanced", 0.7f, 0.6f),
    STRICT("Strict", 1.0f, 1.0f),
}

data class Sketch(
    /** Every stroke, in its layer's own coordinates; see [visibleStrokes] for drawing. */
    val strokes: List<Stroke> = emptyList(),
    /** Colour key: ARGB colour -> what it means ("water", "white pillars"). */
    val colorNames: Map<Int, String> = emptyMap(),
    val style: SketchStyle = SketchStyle.CELESTIAL,
    val follow: FollowLines = FollowLines.LOOSE,
    /** Back to front: first = background, last = foreground. */
    val layers: List<SketchLayer> = listOf(SketchLayer(1L, "Layer 1")),
    val activeLayerId: Long = 1L,
    /** Depth of field: the layer in focus (null = everything sharp) and how strong the blur is (0..1). */
    val focusLayerId: Long? = null,
    val blur: Float = 0.5f,
    /** img2img: how much of the painted colours the AI keeps (0 = lines and words only). */
    val colourKeep: Float = 0.5f,
    private val nextId: Long = 1L,
    private val nextLayerId: Long = 2L,
) {
    val isEmpty: Boolean get() = strokes.isEmpty()

    val activeLayer: SketchLayer get() = layers.firstOrNull { it.id == activeLayerId } ?: layers.last()

    /** 0 = furthest back. */
    fun depthRank(layerId: Long): Int = layers.indexOfFirst { it.id == layerId }

    /**
     * What's actually on the canvas: visible layers back to front, each
     * stroke moved/scaled by its layer and faded by its opacity. Drawing,
     * the AI hint and the prompt all use this.
     */
    fun visibleStrokes(): List<Stroke> {
        val byLayer = strokes.groupBy { it.layerId }
        val out = ArrayList<Stroke>(strokes.size)
        for (layer in layers) {
            if (!layer.visible) continue
            for (s in byLayer[layer.id].orEmpty()) {
                val alpha = (((s.color ushr 24) and 0xFF) * layer.opacity.coerceIn(0f, 1f)).toInt()
                out += s.copy(
                    points = s.points.map(layer::toWorld),
                    width = s.width * layer.scale,
                    color = (alpha shl 24) or (s.color and 0xFFFFFF),
                )
            }
        }
        return out
    }

    /** Named colours that are actually on the canvas (in visible layers). */
    val labels: List<SketchLabel>
        get() {
            val visible = visibleStrokes()
            return colorNames.mapNotNull { (color, text) ->
                val ids = visible.filter { (it.color or 0xFF000000.toInt()) == color }.mapTo(HashSet()) { it.id }
                if (ids.isEmpty()) null else SketchLabel(color.toLong(), text, ids, color)
            }
        }

    /** The layer most of a colour's strokes are on (for "in the foreground"). */
    fun dominantLayer(strokeIds: Set<Long>): SketchLayer? =
        strokes.filter { it.id in strokeIds }.groupingBy { it.layerId }.eachCount()
            .maxByOrNull { it.value }?.key?.let { id -> layers.firstOrNull { it.id == id } }

    fun nameOf(color: Int): String? = colorNames[color]

    /** Strokes whose colour has no name yet. */
    fun unlabelledStrokes(): List<Stroke> = strokes.filter { it.color !in colorNames }

    /** Paint on the active layer; [points] are canvas (screen) coordinates. */
    fun addStroke(points: List<SketchPoint>, width: Float = DEFAULT_BRUSH, color: Int = INK): Sketch {
        if (points.isEmpty()) return this
        val layer = activeLayer
        return copy(
            strokes = strokes + Stroke(
                nextId, points.map(layer::toLocal),
                width.coerceIn(MIN_BRUSH, MAX_BRUSH) / layer.scale, color, layer.id,
            ),
            nextId = nextId + 1,
        )
    }

    /** Say what a colour means. Renaming a colour just replaces its name. */
    fun nameColor(color: Int, text: String): Sketch {
        val clean = text.trim().trimEnd('.', '!', '?').trim()
        if (clean.isEmpty()) return this
        return copy(colorNames = colorNames + (color to clean))
    }

    /** Forget a colour's name; its paint stays. */
    fun removeLabel(labelId: Long): Sketch = copy(colorNames = colorNames - labelId.toInt())

    /** Remove a colour's name AND everything painted in it. */
    fun eraseLabel(labelId: Long): Sketch {
        val color = labelId.toInt()
        return copy(strokes = strokes.filter { it.color != color }, colorNames = colorNames - color)
    }

    /** Undo the last stroke (colour names are kept). */
    fun undo(): Sketch = if (strokes.isEmpty()) this else copy(strokes = strokes.dropLast(1))

    /** Clear everything: strokes, colour names and layers (back to one layer). */
    fun clear(): Sketch = copy(
        strokes = emptyList(), colorNames = emptyMap(),
        layers = listOf(SketchLayer(nextLayerId, "Layer 1")), activeLayerId = nextLayerId,
        focusLayerId = null, nextLayerId = nextLayerId + 1,
    )

    // ---------------- layers ----------------

    fun selectLayer(id: Long): Sketch = if (layers.any { it.id == id }) copy(activeLayerId = id) else this

    /** New empty layer just in front of the active one, and select it. */
    fun addLayer(): Sketch {
        val at = depthRank(activeLayerId).coerceAtLeast(0) + 1
        val l = SketchLayer(nextLayerId, "Layer ${layers.size + 1}")
        return copy(
            layers = layers.toMutableList().apply { add(at.coerceAtMost(size), l) },
            activeLayerId = l.id, nextLayerId = nextLayerId + 1,
        )
    }

    fun updateLayer(id: Long, f: (SketchLayer) -> SketchLayer): Sketch =
        copy(layers = layers.map { if (it.id == id) f(it) else it })

    fun renameLayer(id: Long, name: String): Sketch =
        updateLayer(id) { it.copy(name = name.trim().ifEmpty { it.name }) }

    /** Move a layer towards the front (+1) or the back (-1). */
    fun moveLayer(id: Long, delta: Int): Sketch {
        val i = depthRank(id)
        val j = i + delta
        if (i < 0 || j !in layers.indices) return this
        return copy(layers = layers.toMutableList().apply { add(j, removeAt(i)) })
    }

    fun deleteLayer(id: Long): Sketch {
        if (layers.size <= 1) return copy(strokes = strokes.filter { it.layerId != id })
        val i = depthRank(id)
        val rest = layers.filter { it.id != id }
        return copy(
            layers = rest,
            strokes = strokes.filter { it.layerId != id },
            activeLayerId = if (activeLayerId == id) rest[(i - 1).coerceAtLeast(0)].id else activeLayerId,
            focusLayerId = focusLayerId.takeIf { it != id },
        )
    }

    fun duplicateLayer(id: Long): Sketch {
        val src = layers.firstOrNull { it.id == id } ?: return this
        val l = src.copy(id = nextLayerId, name = "${src.name} copy")
        var nid = nextId
        val copies = strokes.filter { it.layerId == id }.map { it.copy(id = nid++, layerId = l.id) }
        return copy(
            layers = layers.toMutableList().apply { add(depthRank(id) + 1, l) },
            strokes = strokes + copies, activeLayerId = l.id,
            nextId = nid, nextLayerId = nextLayerId + 1,
        )
    }

    /** Fold a layer into the one behind it, keeping where everything appears. */
    fun mergeDown(id: Long): Sketch {
        val i = depthRank(id)
        if (i <= 0) return this
        val top = layers[i]
        val below = layers[i - 1]
        val moved = strokes.map { s ->
            if (s.layerId != id) return@map s
            val a = (((s.color ushr 24) and 0xFF) * (top.opacity / below.opacity.coerceAtLeast(.01f)))
                .toInt().coerceIn(0, 255)
            s.copy(
                points = s.points.map { below.toLocal(top.toWorld(it)) },
                width = s.width * top.scale / below.scale,
                color = (a shl 24) or (s.color and 0xFFFFFF),
                layerId = below.id,
            )
        }
        return copy(
            strokes = moved, layers = layers.filter { it.id != id },
            activeLayerId = below.id, focusLayerId = if (focusLayerId == id) below.id else focusLayerId,
        )
    }

    /** Move tool: shift the active layer by (dx, dy) canvas fractions and scale it by [factor]. */
    fun transformActive(dx: Float, dy: Float, factor: Float = 1f): Sketch =
        updateLayer(activeLayerId) {
            it.copy(dx = it.dx + dx, dy = it.dy + dy, scale = (it.scale * factor).coerceIn(.1f, 10f))
        }

    /** Tap the focus target again to clear it (everything sharp). */
    fun toggleFocus(id: Long): Sketch = copy(focusLayerId = if (focusLayerId == id) null else id)

    fun withBlur(b: Float): Sketch = copy(blur = b.coerceIn(0f, 1f))
    fun withColourKeep(k: Float): Sketch = copy(colourKeep = k.coerceIn(0f, 1f))

    fun withStyle(newStyle: SketchStyle): Sketch = copy(style = newStyle)

    fun withFollow(newFollow: FollowLines): Sketch = copy(follow = newFollow)

    /**
     * Stroke eraser: removes every stroke the eraser path passes over
     * (within [radius], canvas fractions). Labels left with no strokes
     * disappear. Returns this unchanged if nothing was hit.
     */
    fun eraseAlong(path: List<SketchPoint>, radius: Float): Sketch {
        if (path.isEmpty()) return this
        val layer = activeLayer
        val localPath = path.map(layer::toLocal)
        val localRadius = radius / layer.scale
        val hit = HashSet<Long>()
        for (stroke in strokes) {
            if (stroke.layerId != layer.id) continue
            val r = localRadius + stroke.width / 2f
            val r2 = r * r
            outer@ for (p in stroke.points) {
                for (e in localPath) {
                    val dx = p.x - e.x
                    val dy = p.y - e.y
                    if (dx * dx + dy * dy <= r2) {
                        hit.add(stroke.id)
                        break@outer
                    }
                }
            }
        }
        if (hit.isEmpty()) return this
        return copy(strokes = strokes.filter { it.id !in hit })
    }

    /** Bounding box (minX, minY, maxX, maxY) of a set of strokes as they appear on the canvas, or null. */
    fun bounds(strokeIds: Set<Long>): FloatArray? {
        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        var any = false
        for (s in visibleStrokes()) {
            if (s.id !in strokeIds) continue
            val r = s.width / 2f
            for (p in s.points) {
                any = true
                if (p.x - r < minX) minX = p.x - r
                if (p.y - r < minY) minY = p.y - r
                if (p.x + r > maxX) maxX = p.x + r
                if (p.y + r > maxY) maxY = p.y + r
            }
        }
        return if (any) {
            floatArrayOf(minX.coerceAtLeast(0f), minY.coerceAtLeast(0f), maxX.coerceAtMost(1f), maxY.coerceAtMost(1f))
        } else {
            null
        }
    }
}
