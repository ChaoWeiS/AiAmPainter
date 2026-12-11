package com.chao.scenbox.project

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.provider.MediaStore
import com.chao.scenbox.ai.ModelManager
import com.chao.scenbox.layout.Layout
import com.chao.scenbox.layout.LayoutCamera
import com.chao.scenbox.layout.LayoutObject
import com.chao.scenbox.layout.Shape
import com.chao.scenbox.scene.Vec3
import com.chao.scenbox.sketch.FollowLines
import com.chao.scenbox.sketch.Sketch
import com.chao.scenbox.sketch.SketchLayer
import com.chao.scenbox.sketch.SketchPoint
import com.chao.scenbox.sketch.SketchStyle
import com.chao.scenbox.sketch.Stroke
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Saved work (2026-12-11). One project = a folder:
 *   <name>/project.json   the painting (layers, strokes, colour names) or the 3D layout
 *   <name>/ai.png         the last AI picture, if any
 *   <name>/thumb.png      small preview for the Open list
 * Kept in /sdcard/AiAmPainter/projects when "All files access" is on (so
 * they survive reinstalling the app), else in the app's own folder.
 */
object Projects {

    enum class Kind { PAINT, LAYOUT }

    data class Entry(val name: String, val kind: Kind, val dir: File, val modified: Long) {
        val thumb: File get() = File(dir, "thumb.png")
    }

    fun root(context: Context): File =
        (if (ModelManager.hasAllFilesAccess()) File(ModelManager.sharedRoot(), "projects")
        else File(context.getExternalFilesDir(null), "projects")).also { it.mkdirs() }

    fun defaultName(kind: Kind): String =
        (if (kind == Kind.PAINT) "Painting " else "Scene ") +
            SimpleDateFormat("yyyy-MM-dd HH.mm", Locale.US).format(Date())

    fun list(context: Context): List<Entry> =
        root(context).listFiles()?.mapNotNull { dir ->
            val f = File(dir, "project.json")
            if (!f.exists()) return@mapNotNull null
            val kind = runCatching { Kind.valueOf(JSONObject(f.readText()).getString("kind")) }.getOrNull() ?: return@mapNotNull null
            Entry(dir.name, kind, dir, f.lastModified())
        }?.sortedByDescending { it.modified } ?: emptyList()

    private fun safe(name: String) = name.trim().replace(Regex("[\\\\/:*?\"<>|]"), "_").ifBlank { "Untitled" }

    private fun write(context: Context, name: String, json: JSONObject, ai: Bitmap?, thumb: Bitmap?): File {
        val dir = File(root(context), safe(name)).also { it.mkdirs() }
        File(dir, "project.json").writeText(json.toString())
        ai?.let { b -> File(dir, "ai.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) } }
        thumb?.let { b ->
            val small = Bitmap.createScaledBitmap(b, 160, 160, true)
            File(dir, "thumb.png").outputStream().use { small.compress(Bitmap.CompressFormat.PNG, 90, it) }
        }
        return dir
    }

    fun loadAi(entry: Entry): Bitmap? = File(entry.dir, "ai.png").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.path) }

    // ---------------------------------------------------------------- painting

    fun savePainting(context: Context, name: String, s: Sketch, ai: Bitmap?, thumb: Bitmap?): File {
        val j = JSONObject()
        j.put("kind", Kind.PAINT.name).put("version", 1)
        j.put("style", s.style.name).put("follow", s.follow.name)
        j.put("activeLayer", s.activeLayerId).put("blur", s.blur.toDouble()).put("colourKeep", s.colourKeep.toDouble())
        s.focusLayerId?.let { j.put("focus", it) }
        j.put("colorNames", JSONObject().also { o -> s.colorNames.forEach { (c, n) -> o.put(c.toString(), n) } })
        j.put("layers", JSONArray().also { a ->
            s.layers.forEach { l ->
                a.put(JSONObject().put("id", l.id).put("name", l.name).put("visible", l.visible)
                    .put("opacity", l.opacity.toDouble()).put("dx", l.dx.toDouble()).put("dy", l.dy.toDouble())
                    .put("scale", l.scale.toDouble()))
            }
        })
        j.put("strokes", JSONArray().also { a ->
            s.strokes.forEach { st ->
                val pts = JSONArray()
                st.points.forEach { p -> pts.put(p.x.toDouble()); pts.put(p.y.toDouble()) }
                a.put(JSONObject().put("id", st.id).put("w", st.width.toDouble()).put("c", st.color)
                    .put("layer", st.layerId).put("p", pts))
            }
        })
        return write(context, name, j, ai, thumb)
    }

    fun loadPainting(entry: Entry): Sketch {
        val j = JSONObject(File(entry.dir, "project.json").readText())
        val layers = j.getJSONArray("layers").let { a ->
            (0 until a.length()).map { i ->
                val o = a.getJSONObject(i)
                SketchLayer(o.getLong("id"), o.getString("name"), o.optBoolean("visible", true),
                    o.optDouble("opacity", 1.0).toFloat(), o.optDouble("dx", 0.0).toFloat(),
                    o.optDouble("dy", 0.0).toFloat(), o.optDouble("scale", 1.0).toFloat())
            }
        }
        val strokes = j.getJSONArray("strokes").let { a ->
            (0 until a.length()).map { i ->
                val o = a.getJSONObject(i)
                val p = o.getJSONArray("p")
                Stroke(
                    o.getLong("id"),
                    (0 until p.length() / 2).map { k -> SketchPoint(p.getDouble(2 * k).toFloat(), p.getDouble(2 * k + 1).toFloat()) },
                    o.getDouble("w").toFloat(), o.getInt("c"), o.optLong("layer", layers.first().id),
                )
            }
        }
        val names = j.optJSONObject("colorNames")?.let { o -> o.keys().asSequence().associate { it.toInt() to o.getString(it) } } ?: emptyMap()
        return Sketch(
            strokes = strokes,
            colorNames = names,
            style = runCatching { SketchStyle.valueOf(j.getString("style")) }.getOrDefault(SketchStyle.CELESTIAL),
            follow = runCatching { FollowLines.valueOf(j.getString("follow")) }.getOrDefault(FollowLines.LOOSE),
            layers = layers,
            activeLayerId = j.optLong("activeLayer", layers.last().id),
            focusLayerId = if (j.has("focus")) j.getLong("focus") else null,
            blur = j.optDouble("blur", 0.5).toFloat(),
            colourKeep = j.optDouble("colourKeep", 0.5).toFloat(),
            nextId = (strokes.maxOfOrNull { it.id } ?: 0L) + 1,
            nextLayerId = layers.maxOf { it.id } + 1,
        )
    }

    // ---------------------------------------------------------------- 3D layout

    fun saveLayout(context: Context, name: String, l: Layout, ai: Bitmap?, thumb: Bitmap?): File {
        fun v(v: Vec3) = JSONArray().put(v.x.toDouble()).put(v.y.toDouble()).put(v.z.toDouble())
        val j = JSONObject().put("kind", Kind.LAYOUT.name).put("version", 1).put("style", l.style.name)
        val c = l.camera
        j.put("camera", JSONObject().put("az", c.azimuthDeg.toDouble()).put("el", c.elevationDeg.toDouble())
            .put("dist", c.distance.toDouble()).put("target", v(c.target)).put("fov", c.fovDeg.toDouble()))
        j.put("objects", JSONArray().also { a ->
            l.objects.forEach { o ->
                a.put(JSONObject().put("id", o.id).put("shape", o.shape.name).put("base", v(o.base)).put("size", v(o.size))
                    .put("yaw", o.yaw.toDouble()).put("roll", o.roll.toDouble()).put("soft", o.soft).put("label", o.label))
            }
        })
        return write(context, name, j, ai, thumb)
    }

    fun loadLayout(entry: Entry): Layout {
        val j = JSONObject(File(entry.dir, "project.json").readText())
        fun v(a: JSONArray) = Vec3(a.getDouble(0).toFloat(), a.getDouble(1).toFloat(), a.getDouble(2).toFloat())
        val c = j.getJSONObject("camera")
        val objs = j.getJSONArray("objects").let { a ->
            (0 until a.length()).map { i ->
                val o = a.getJSONObject(i)
                LayoutObject(o.getInt("id"), Shape.valueOf(o.getString("shape")), v(o.getJSONArray("base")),
                    v(o.getJSONArray("size")), o.optDouble("yaw", 0.0).toFloat(), o.optDouble("roll", 0.0).toFloat(),
                    o.optBoolean("soft"), o.optString("label"))
            }
        }
        return Layout(
            objects = objs,
            camera = LayoutCamera(c.getDouble("az").toFloat(), c.getDouble("el").toFloat(), c.getDouble("dist").toFloat(),
                v(c.getJSONArray("target")), c.optDouble("fov", 50.0).toFloat()),
            style = runCatching { SketchStyle.valueOf(j.getString("style")) }.getOrDefault(SketchStyle.CELESTIAL),
            nextId = (objs.maxOfOrNull { it.id } ?: 0) + 1,
        )
    }

    // ---------------------------------------------------------------- gallery

    /** Put a picture in the gallery (Pictures/AiAmPainter). Returns true on success. */
    fun exportToGallery(context: Context, name: String, bitmap: Bitmap): Boolean = runCatching {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "${safe(name)}.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            if (Build.VERSION.SDK_INT >= 29) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/AiAmPainter")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return false
        resolver.openOutputStream(uri)?.use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        if (Build.VERSION.SDK_INT >= 29) {
            values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
        }
        true
    }.getOrDefault(false)
}
