package com.chao.scenbox.sketch

/**
 * The drawing-pad model — Chao's original idea:
 *
 *   Draw a few vertical rectangles, say "white pillars" -> the AI paints
 *   pillars there. Draw horizontal lines below, say "stairs" -> stairs
 *   appear below the pillars.
 *
 * So a sketch is just strokes plus labels. A label names a GROUP of
 * strokes: when Chao names something, every stroke drawn since the last
 * label (the "unlabelled" ones) joins that label. Strokes nobody named
 * still shape the picture (they are in the ControlNet hint), they just
 * carry no words.
 *
 * Coordinates are normalised 0..1 (x right, y down) on a square canvas,
 * so the sketch maps 1:1 onto the 512x512 hint whatever the screen size.
 * Everything is immutable: each edit returns a new Sketch, which makes
 * it safe to hand a snapshot to the generation thread.
 */
data class SketchPoint(val x: Float, val y: Float)

/**
 * [width] is the brush width as a fraction of the canvas side, so it
 * looks the same on screen and in the 512px hint.
 */
data class Stroke(val id: Long, val points: List<SketchPoint>, val width: Float = DEFAULT_BRUSH)

const val DEFAULT_BRUSH = 0.006f
const val MIN_BRUSH = 0.002f
const val MAX_BRUSH = 0.04f

data class SketchLabel(
    val id: Long,
    val text: String,
    val strokeIds: Set<Long>,
    /** Index into the UI palette so each label keeps its colour. */
    val colorIndex: Int,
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
    val labels: List<SketchLabel> = emptyList(),
    val style: SketchStyle = SketchStyle.CELESTIAL,
    val follow: FollowLines = FollowLines.BALANCED,
    private val nextId: Long = 1L,
) {
    val isEmpty: Boolean get() = strokes.isEmpty()

    fun labelOf(strokeId: Long): SketchLabel? = labels.firstOrNull { strokeId in it.strokeIds }

    /** Strokes not yet in any label — the ones the next spoken name will take. */
    fun unlabelledStrokes(): List<Stroke> {
        val named = labels.flatMapTo(HashSet()) { it.strokeIds }
        return strokes.filter { it.id !in named }
    }

    fun addStroke(points: List<SketchPoint>, width: Float = DEFAULT_BRUSH): Sketch {
        if (points.isEmpty()) return this
        return copy(
            strokes = strokes + Stroke(nextId, points, width.coerceIn(MIN_BRUSH, MAX_BRUSH)),
            nextId = nextId + 1,
        )
    }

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
        return copy(
            strokes = strokes.filter { it.id !in hit },
            labels = labels
                .map { it.copy(strokeIds = it.strokeIds - hit) }
                .filter { it.strokeIds.isNotEmpty() },
        )
    }

    /**
     * Name every unlabelled stroke. If the text matches an existing
     * label ("pillars" again after drawing one more pillar), the strokes
     * join that label instead of making a second one.
     * Returns this unchanged if there is nothing unlabelled or no text.
     */
    fun labelPending(text: String): Sketch {
        val clean = text.trim().trimEnd('.', '!', '?').trim()
        val pending = unlabelledStrokes().map { it.id }.toSet()
        if (clean.isEmpty() || pending.isEmpty()) return this
        val existing = labels.firstOrNull { it.text.equals(clean, ignoreCase = true) }
        return if (existing != null) {
            copy(labels = labels.map {
                if (it.id == existing.id) it.copy(strokeIds = it.strokeIds + pending) else it
            })
        } else {
            val color = (labels.maxOfOrNull { it.colorIndex } ?: -1) + 1
            copy(
                labels = labels + SketchLabel(nextId, clean, pending, color),
                nextId = nextId + 1,
            )
        }
    }

    fun renameLabel(labelId: Long, text: String): Sketch {
        val clean = text.trim()
        if (clean.isEmpty()) return this
        return copy(labels = labels.map { if (it.id == labelId) it.copy(text = clean) else it })
    }

    /** Remove the name only; its strokes become unlabelled again. */
    fun removeLabel(labelId: Long): Sketch = copy(labels = labels.filter { it.id != labelId })

    /** Remove the label AND its strokes. */
    fun eraseLabel(labelId: Long): Sketch {
        val label = labels.firstOrNull { it.id == labelId } ?: return this
        return copy(
            strokes = strokes.filter { it.id !in label.strokeIds },
            labels = labels.filter { it.id != labelId },
        )
    }

    /** Undo the last stroke; a label left with no strokes disappears. */
    fun undo(): Sketch {
        val last = strokes.lastOrNull() ?: return this
        return copy(
            strokes = strokes.dropLast(1),
            labels = labels
                .map { it.copy(strokeIds = it.strokeIds - last.id) }
                .filter { it.strokeIds.isNotEmpty() },
        )
    }

    fun clear(): Sketch = copy(strokes = emptyList(), labels = emptyList())

    fun withStyle(newStyle: SketchStyle): Sketch = copy(style = newStyle)

    fun withFollow(newFollow: FollowLines): Sketch = copy(follow = newFollow)

    /** Bounding box (minX, minY, maxX, maxY) of a set of strokes, or null. */
    fun bounds(strokeIds: Set<Long>): FloatArray? {
        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        var any = false
        for (s in strokes) {
            if (s.id !in strokeIds) continue
            for (p in s.points) {
                any = true
                if (p.x < minX) minX = p.x
                if (p.y < minY) minY = p.y
                if (p.x > maxX) maxX = p.x
                if (p.y > maxY) maxY = p.y
            }
        }
        return if (any) floatArrayOf(minX, minY, maxX, maxY) else null
    }
}
