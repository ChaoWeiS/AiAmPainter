package com.chao.scenbox.ai

import android.content.Context
import java.io.File

/**
 * The CLIP tokenizer files (vocab.json + merges.txt) shipped inside the APK
 * (assets/tokenizer, 1.5 MB), so prompts always tokenize properly.
 *
 * Qualcomm's painter bundles don't include them; without them the engine
 * fell back to hashed token ids, the prompt meant nothing, and the painter
 * only followed the lines — grey "beaded" paintings on the Pad, 2026-12-11.
 * Same files as openai/clip-vit-large-patch14 (built from open_clip's
 * bpe_simple_vocab_16e6; 49,408 tokens, 961,143 + 524,619 bytes).
 */
object BundledTokenizer {
    /** Copies the asset files to the app's files dir once; returns (vocab, merges). */
    fun files(context: Context): Pair<File, File> {
        val dir = File(context.filesDir, "tokenizer").also { it.mkdirs() }
        val out = listOf("vocab.json", "merges.txt").map { name ->
            File(dir, name).also { f ->
                if (!f.exists() || f.length() == 0L) {
                    context.assets.open("tokenizer/$name").use { input -> f.outputStream().use { input.copyTo(it) } }
                }
            }
        }
        return out[0] to out[1]
    }
}
