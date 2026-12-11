package com.chao.scenbox.ai

import android.content.Context
import android.os.Build
import android.os.Environment
import java.io.File

/**
 * Where the NPU models live, and how to know if they are really there.
 *
 * Models are NOT in the APK and NOT in git (see .gitignore). They are
 * sideloaded once, to the app's external files directory:
 *
 *   /sdcard/Android/data/com.chao.scenbox/files/models/
 *     stable_diffusion_v1_5/
 *       metadata.json
 *       text_encoder_onnx/text_encoder.onnx + text_encoder.bin
 *       unet_onnx/unet.onnx + unet.bin
 *       vae_onnx/vae.onnx + vae.bin
 *       vocab.json, merges.txt   (CLIP tokenizer — fetched from
 *         openai/clip-vit-large-patch14; NOT shipped in the AI Hub
 *         bundles, so they are added to this dir before sideloading)
 *     controlnet_canny/
 *       metadata.json
 *       controlnet_onnx/controlnet.onnx + controlnet.bin
 *       unet_onnx/unet.onnx + unet.bin   (the ControlNet-wired UNet —
 *         a DIFFERENT graph from the SD UNet: it takes the 13
 *         controlnet_downblockN / midblock inputs. The engine uses
 *         THIS UNet, not the SD one, when ControlNet is present.)
 *
 * Verified against the downloaded Qualcomm AI Hub v0.67.0 bundles
 * (see docs/MODELS.md):
 * - Build: `qualcomm-snapdragon-8-elite-for-galaxy` (SM8750 / Hexagon
 *   v79 — do NOT use gen5/gen6 builds).
 * - SD bundle unzipped: 1,103,635,976 bytes. ControlNet bundle
 *   unzipped: 1,472,800,884 bytes. Total on-device ~2.4 GiB —
 *   free ~3 GB on the Pad first.
 * - The ControlNet bundle also ships its own text_encoder / VAE
 *   (whose .bin files differ in hash from the SD ones) — they are
 *   NOT required; only its controlnet + unet are used. Do not dedup
 *   the .bins without testing on-device.
 * - Every .onnx wrapper has a sibling .bin (the QAIRT context) that
 *   must be sideloaded next to it; a missing .bin counts as missing.
 *
 * The .onnx filenames vary a little between releases, so resolution
 * tries a candidate list per submodel instead of one hard-coded name.
 * A file that is present under any candidate name counts.
 */
object ModelManager {

    data class ModelCheck(val id: String, val present: Boolean, val missingFiles: List<String>)

    /** Submodel -> candidate relative paths inside its model dir. */
    private val CANDIDATES = mapOf(
        "text_encoder" to listOf("text_encoder_onnx/text_encoder.onnx"),
        "unet" to listOf("unet_onnx/unet.onnx"),
        "vae" to listOf("vae_onnx/vae.onnx", "vae_decoder_onnx/vae_decoder.onnx"),
        "controlnet" to listOf("controlnet_onnx/controlnet.onnx"),
    )

    /** Model dir id -> submodels it must contain. */
    private val REQUIRED = mapOf(
        "stable_diffusion_v1_5" to listOf("text_encoder", "unet", "vae"),
        // The ControlNet bundle's own UNet is required: it is the
        // ControlNet-wired graph (13 extra inputs). Its text_encoder
        // and VAE duplicates are NOT required.
        "controlnet_canny" to listOf("controlnet", "unet"),
    )

    /** The app's own copy of imported models (the old Import button). */
    fun modelsDir(context: Context): File =
        File(context.getExternalFilesDir(null), "models")

    const val SD_ID = "stable_diffusion_v1_5"
    const val CN_ID = "controlnet_canny"
    /** The one-step live-preview models (training/sdxs_export.py), see SdxsEngine. */
    const val SDXS_ID = "sdxs_512"

    // ---------------------------------------------------------------- finder
    // (2026-12-11) Models are read where they are — Downloads, Documents or
    // the shared /sdcard/AiAmPainter/models folder — once "All files access"
    // is allowed, so the 2+ GB bundles aren't copied into the app. Several
    // bundles of one kind (e.g. a celestial-trained painter) can sit side by
    // side; Setup picks which one is used.

    data class FoundBundle(val kind: String, val dir: File, val complete: Boolean, val missing: List<String>)

    fun hasAllFilesAccess(): Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && Environment.isExternalStorageManager()

    /** Drop your models here (any sub-folder); also where projects are saved. */
    fun sharedRoot(): File = File(Environment.getExternalStorageDirectory(), "AiAmPainter")
    fun userModelsDir(): File = File(sharedRoot(), "models")

    @Volatile private var cache: List<FoundBundle>? = null

    fun scan(context: Context, force: Boolean = false): List<FoundBundle> {
        cache?.let { if (!force) return it }
        val roots = mutableListOf(modelsDir(context))
        if (hasAllFilesAccess()) {
            runCatching { userModelsDir().mkdirs() }
            val ext = Environment.getExternalStorageDirectory()
            roots += listOf(userModelsDir(), File(ext, Environment.DIRECTORY_DOWNLOADS), File(ext, Environment.DIRECTORY_DOCUMENTS))
        }
        val found = LinkedHashMap<String, FoundBundle>()
        fun visit(dir: File, depth: Int) {
            if (!dir.isDirectory || dir.name.startsWith(".")) return
            val kind = kindOf(dir)
            if (kind != null) {
                val missing = missingIn(kind, dir)
                found.putIfAbsent(dir.canonicalPath, FoundBundle(kind, dir, missing.isEmpty(), missing))
                return
            }
            if (depth <= 0) return
            dir.listFiles()?.filter { it.isDirectory }?.forEach { visit(it, depth - 1) }
        }
        for (r in roots) visit(r, 3)
        return found.values.toList().also { cache = it }
    }

    /** What kind of bundle a folder is: by its name, else by what's inside. */
    private fun kindOf(dir: File): String? {
        val n = dir.name.lowercase()
        val kids = dir.list()?.toSet() ?: return null
        return when {
            n.startsWith(SDXS_ID) || ("painter" in kids && "text_encoder" in kids) -> SDXS_ID
            n.startsWith(CN_ID) || "controlnet_onnx" in kids -> CN_ID
            n.startsWith(SD_ID) || ("unet_onnx" in kids && "text_encoder_onnx" in kids) -> SD_ID
            else -> null
        }
    }

    private fun missingIn(kind: String, dir: File): List<String> {
        if (kind == SDXS_ID) {
            return listOf("text_encoder", "painter").filterNot { part ->
                val d = File(dir, part)
                d.walkTopDown().any { it.isFile && it.extension == "onnx" } && d.walkTopDown().any { it.isFile && it.extension == "bin" }
            }
        }
        val missing = mutableListOf<String>()
        for (sub in REQUIRED[kind].orEmpty()) {
            val file = resolveFile(dir, CANDIDATES[sub] ?: listOf("$sub.onnx"))
            when {
                file == null -> missing += CANDIDATES[sub]?.first() ?: "$sub.onnx"
                !binSibling(file).exists() -> missing += binSibling(file).name
            }
        }
        if (!File(dir, "metadata.json").exists()) missing += "metadata.json"
        return missing
    }

    private fun prefs(context: Context) = context.getSharedPreferences("models", Context.MODE_PRIVATE)

    /** Use this folder for [kind] from now on (Setup's picker). */
    fun select(context: Context, kind: String, dir: File) {
        prefs(context).edit().putString("sel_$kind", dir.canonicalPath).apply()
    }

    /** The folder used for [kind]: the chosen one, else the first complete one found, else the app's own copy. */
    fun bundleDir(context: Context, kind: String): File {
        val all = scan(context).filter { it.kind == kind }
        val chosen = prefs(context).getString("sel_$kind", null)
        return all.firstOrNull { it.complete && it.dir.canonicalPath == chosen }?.dir
            ?: all.firstOrNull { it.complete }?.dir
            ?: File(modelsDir(context), kind)
    }

    fun sdxsDir(context: Context): File = bundleDir(context, SDXS_ID)

    /** Both compiled parts present, each .onnx with a .bin somewhere next to it. */
    fun sdxsPresent(context: Context): Boolean {
        val dir = sdxsDir(context)
        return listOf("text_encoder", "painter").all { part ->
            val d = File(dir, part)
            d.walkTopDown().any { it.isFile && it.extension == "onnx" } &&
                d.walkTopDown().any { it.isFile && it.extension == "bin" }
        }
    }

    /** First candidate that exists in [dir], or null. */
    fun resolveFile(dir: File, candidates: List<String>): File? =
        candidates.map { File(dir, it) }.firstOrNull { it.exists() }

    /** The .bin sibling (QAIRT context) for a resolved .onnx file. */
    fun binSibling(onnxFile: File): File =
        File(onnxFile.parentFile, onnxFile.nameWithoutExtension + ".bin")

    /**
     * Resolves every required file. Returns role -> (submodel -> file),
     * including `metadata` per role dir and `vocab` / `merges` when
     * found, or null if any required file (or its .bin sibling) is
     * missing.
     */
    fun resolveModelFiles(context: Context): Map<String, Map<String, File>>? {
        val base = modelsDir(context)
        val result = mutableMapOf<String, MutableMap<String, File>>()
        for ((modelId, submodels) in REQUIRED) {
            val dir = bundleDir(context, modelId)
            val roleFiles = mutableMapOf<String, File>()
            for (sub in submodels) {
                val file = resolveFile(dir, CANDIDATES[sub] ?: listOf("$sub.onnx"))
                    ?: return null
                if (!binSibling(file).exists()) return null
                roleFiles[sub] = file
            }
            val metadata = File(dir, "metadata.json")
            if (!metadata.exists()) return null
            roleFiles["metadata"] = metadata
            result[modelId] = roleFiles
        }
        // Tokenizer files: SD bundle dir first, then loose in models/.
        val sdDir = bundleDir(context, SD_ID)
        for (name in listOf("vocab.json", "merges.txt")) {
            val found = listOf(File(sdDir, name), File(base, name)).firstOrNull { it.exists() }
            if (found != null) {
                result.getOrPut("stable_diffusion_v1_5") { mutableMapOf() }[
                    if (name == "vocab.json") "vocab" else "merges"
                ] = found
            }
        }
        return result
    }

    /** True only if every required file for every model exists. */
    fun checkModels(context: Context): List<ModelCheck> {
        return REQUIRED.map { (id, submodels) ->
            val dir = bundleDir(context, id)
            val missing = mutableListOf<String>()
            for (sub in submodels) {
                val file = resolveFile(dir, CANDIDATES[sub] ?: listOf("$sub.onnx"))
                if (file == null) {
                    missing.add("$id/${CANDIDATES[sub]?.first() ?: "$sub.onnx"}")
                } else if (!binSibling(file).exists()) {
                    missing.add("$id/${binSibling(file).name}")
                }
            }
            if (!File(dir, "metadata.json").exists()) {
                missing.add("$id/metadata.json")
            }
            ModelCheck(id, missing.isEmpty(), missing)
        }
    }

    fun allPresent(context: Context): Boolean =
        checkModels(context).all { it.present }
}
