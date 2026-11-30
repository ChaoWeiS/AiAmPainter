package com.chao.scenbox.ai

import android.content.Context
import java.io.File

/**
 * Where the NPU models live, and how to know if they are really there.
 *
 * Models are NOT in the APK and NOT in git (see .gitignore). They are
 * sideloaded once, to the app's external files directory:
 *
 *   /sdcard/Android/data/com.chao.scenbox/files/models/
 *     stable_diffusion_v1_5/   (text encoder + UNet + VAE, .bin + .onnx + metadata.json)
 *     controlnet_canny/        (ControlNet, .bin + .onnx + metadata.json)
 *     vocab.json, merges.txt   (CLIP tokenizer — in the SD 1.5 bundle)
 *
 * Expected sizes (check on download — do not trust these blindly):
 * - ControlNet-Canny: 1.4 GB (stated on its Hugging Face page).
 * - Stable Diffusion 1.5 bundle: ~1-2 GB total for the three graphs;
 *   verify against the Qualcomm AI Hub download page for the
 *   Snapdragon 8 Elite build before downloading.
 * Total on-device: roughly 3 GB free space needed, plus working room.
 *
 * Chipset note: download the build for the PAD's chip, not "8 Elite
 * For Galaxy" and not Gen 5/Gen 6. The Pad 8 Pro is Snapdragon 8 Elite
 * (SM8750, Hexagon v79). A context binary compiled for another Hexagon
 * version will not run. If the AI Hub page offers no plain "Snapdragon
 * 8 Elite" precompiled build for a model, use the Qualcomm AI Hub
 * Models library to export one for that chipset (see docs/MODELS.md).
 */
object ModelManager {

    data class ModelCheck(val id: String, val present: Boolean, val missingFiles: List<String>)

    // PLACEHOLDER filenames — verify against the actual bundle listing
    // after downloading (AI Hub bundle layouts change between releases).
    // Treat a mismatch here as a bug to fix, not as a missing model.
    private val REQUIRED = mapOf(
        "stable_diffusion_v1_5" to listOf("text_encoder.onnx", "unet.onnx", "vae_decoder.onnx", "metadata.json"),
        "controlnet_canny" to listOf("controlnet.onnx", "metadata.json"),
    )

    fun modelsDir(context: Context): File =
        File(context.getExternalFilesDir(null), "models")

    /** True only if every required file for every model exists. */
    fun checkModels(context: Context): List<ModelCheck> {
        val dir = modelsDir(context)
        return REQUIRED.map { (id, files) ->
            val missing = files.filter { !File(dir, "$id/$it").exists() }
            ModelCheck(id, missing.isEmpty(), missing)
        }
    }

    fun allPresent(context: Context): Boolean =
        checkModels(context).all { it.present }
}
