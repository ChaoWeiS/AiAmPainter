package com.chao.scenbox.ai

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import java.io.File

/**
 * In-app model import (added 2026-12-01).
 *
 * Why this exists: Chao downloaded the two patched model zips to his
 * Pad, unzipped them in Downloads, but the Files app will not show
 * the Android/data folder, so he cannot move them manually to
 *   /sdcard/Android/data/com.chao.scenbox/files/models/
 * by hand. This importer lets the app itself copy them there, using
 * the system folder picker (SAF OpenDocumentTree) — no Files-app
 * navigation into Android/data, no adb, no Mac needed.
 *
 * Flow (from EditorScreen): the user taps "Import models", picks the
 * unzipped folder (e.g. Downloads/stable_diffusion_v1_5), the folder
 * is copied recursively into models/<bundle>/, then the user taps
 * "Import models" again and picks the other bundle. Picking a parent
 * folder that contains BOTH bundle folders also works — both are
 * copied in one go.
 *
 * Bundle detection: a picked folder named stable_diffusion_v1_5 /
 * controlnet_canny is that bundle; a folder containing a
 * controlnet_onnx/ subdir is ControlNet, otherwise (text_encoder /
 * unet / vae present, or metadata.json only) it is SD 1.5. A picked
 * folder containing both bundle subfolders is treated as a parent.
 *
 * Copying runs on Dispatchers.IO from the caller. The .bin files are
 * ~840 MB each, so a bundle copy takes a while — the caller shows
 * progress via the returned file count / byte count. A re-import
 * wipes the destination bundle dir first, so a partial earlier copy
 * cannot leave stale files behind.
 */
object ModelImporter {

    data class ImportResult(
        val bundleId: String,
        val filesCopied: Int,
        val bytesCopied: Long,
    )

    private const val SD_ID = "stable_diffusion_v1_5"
    private const val CN_ID = "controlnet_canny"

    /** Copy one picked tree into models/. Returns one result per bundle copied. */
    fun importTree(context: Context, treeUri: Uri): List<ImportResult> {
        val root = DocumentFile.fromTreeUri(context, treeUri)
            ?: throw IllegalStateException("Could not open the picked folder.")
        // Keep read access for the copy (the picker grants it for this
        // session; persist it so a long copy is not cut off).
        try {
            context.contentResolver.takePersistableUriPermission(
                treeUri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        } catch (_: Exception) {
            // Non-persistable grants still work for the immediate copy.
        }
        val modelsDir = ModelManager.modelsDir(context)
        val results = mutableListOf<ImportResult>()
        val childNames = root.listFiles().mapNotNull { it.name }.toSet()
        // The live-preview models (sdxs_512 from the Legend's export
        // script): the folder itself, or a parent holding it.
        val sdxsId = ModelManager.SDXS_ID
        if (root.name == sdxsId || "painter" in childNames) {
            return listOf(copyBundle(context, root, File(modelsDir, sdxsId), sdxsId))
        }
        if (sdxsId in childNames && SD_ID !in childNames && CN_ID !in childNames) {
            val child = root.listFiles().first { it.name == sdxsId }
            return listOf(copyBundle(context, child, File(modelsDir, sdxsId), sdxsId))
        }
        if (SD_ID in childNames || CN_ID in childNames) {
            // Parent folder containing one or both bundles.
            for (child in root.listFiles()) {
                val name = child.name ?: continue
                if (name == SD_ID || name == CN_ID || name == sdxsId) {
                    results += copyBundle(context, child, File(modelsDir, name), name)
                }
            }
            if (results.isEmpty()) {
                throw IllegalStateException(
                    "That folder does not contain $SD_ID or $CN_ID.",
                )
            }
            return results
        }
        val bundleId = when {
            root.name == SD_ID || root.name == CN_ID -> root.name!!
            "controlnet_onnx" in childNames -> CN_ID
            else -> SD_ID
        }
        return listOf(copyBundle(context, root, File(modelsDir, bundleId), bundleId))
    }

    private fun copyBundle(
        context: Context,
        source: DocumentFile,
        destDir: File,
        bundleId: String,
    ): ImportResult {
        if (!source.isDirectory) {
            throw IllegalStateException("Pick a folder, not a file.")
        }
        destDir.deleteRecursively()
        destDir.mkdirs()
        var files = 0
        var bytes = 0L
        fun copyDir(src: DocumentFile, dest: File) {
            dest.mkdirs()
            for (child in src.listFiles()) {
                val name = child.name ?: continue
                if (child.isDirectory) {
                    copyDir(child, File(dest, name))
                } else if (child.isFile) {
                    val out = File(dest, name)
                    context.contentResolver.openInputStream(child.uri)?.use { input ->
                        out.outputStream().use { output ->
                            bytes += input.copyTo(output)
                        }
                    } ?: throw IllegalStateException("Could not read $name.")
                    files++
                }
            }
        }
        copyDir(source, destDir)
        if (files == 0) {
            throw IllegalStateException("The picked folder was empty.")
        }
        return ImportResult(bundleId, files, bytes)
    }

    /** Human-readable missing-bundle summary after an import, for the UI. */
    fun missingSummary(context: Context): String {
        val checks = ModelManager.checkModels(context)
        val missing = checks.filter { !it.present }.map { it.id }
        return when {
            missing.isEmpty() -> "All models present."
            missing.size == checks.size -> "Both bundles still missing."
            else -> "${missing.joinToString(" and ")} still missing."
        }
    }
}
