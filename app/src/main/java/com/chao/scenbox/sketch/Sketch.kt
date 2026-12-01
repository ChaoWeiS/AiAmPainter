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
)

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
    val strokes: List<Stroke> = emptyList(),
    /** Colour key: ARGB colour -> what it means ("water", "white pillars"). */
    val colorNames: Map<Int, String> = emptyMap(),
    val style: SketchStyle = SketchStyle.CELESTIAL,
    val follow: FollowLines = FollowLines.LOOSE,
    private val nextId: Long = 1L,
) {
    val isEmpty: Boolean get() = strokes.isEmpty()

    /** Named colours that are actually used on the canvas. */
    val labels: List<SketchLabel>
        get() = colorNames.mapNotNull { (color, text) ->
            val ids = strokes.filter { it.color == color }.mapTo(HashSet()) { it.id }
            if (ids.isEmpty()) null else SketchLabel(color.toLong(), text, ids, color)
        }

    fun nameOf(color: Int): String? = colorNames[color]

    /** Strokes whose colour has no name yet. */
    fun unlabelledStrokes(): List<Stroke> = strokes.filter { it.color !in colorNames }

    fun addStroke(points: List<SketchPoint>, width: Float = DEFAULT_BRUSH, color: Int = INK): Sketch {
        if (points.isEmpty()) return this
        return copy(
            strokes = strokes + Stroke(nextId, points, width.coerceIn(MIN_BRUSH, MAX_BRUSH), color),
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

    fun clear(): Sketch = copy(strokes = emptyList(), colorNames = emptyMap())

    fun withStyle(newStyle: SketchStyle): Sketch = copy(style = newStyle)

    fun withFollow(newFollow: FollowLines): Sketch = copy(follow = newFollow)

    /**
     * Stroke eraser: removes every stroke the eraser path passes over
     * (within [radius], canvas fractions). Labels left with no strokes
     * disappear. Returns this unchanged if nothing was hit.
     */
    fun eraseAlong(path: List<SketchPoint>, radius: Float): Sketch {
        if (path.isEmpty()) return this
        val hit = HashSet<Long>()
        for (stroke in strokes) {
            val r = radius + stroke.width / 2f
            val r2 = r * r
            outer@ for (p in stroke.points) {
                for (e in path) {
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

    /** Bounding box (minX, minY, maxX, maxY) of a set of strokes, or null. */
    fun bounds(strokeIds: Set<Long>): FloatArray? {
        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        var any = false
        for (s in strokes) {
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
