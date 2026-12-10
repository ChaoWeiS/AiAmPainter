package com.chao.scenbox.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.qnnpluginep.getEpName as getQnnPluginEpName
import ai.onnxruntime.qnnpluginep.getLibraryPath as getQnnPluginEpLibraryPath
import android.content.Context
import android.system.Os
import android.util.Log
import java.io.File

/**
 * NPU plumbing shared by both engines (the 20-step painter,
 * [QnnDiffusionEngine], and the one-step live preview, [SdxsEngine]).
 * The same steps that made the painter load on the Pad (2026-12-01):
 * library paths first, plugin EP registered once per process, then
 * sessions with backend_path OR backend_type (never both).
 */
object QnnRuntime {
    private const val TAG = "QnnRuntime"

    @Volatile
    private var registered = false

    /** Registering the plugin twice throws; the OrtEnvironment is process-wide. */
    @Synchronized
    fun ensureRegistered(env: OrtEnvironment) {
        if (registered) return
        val libraryPath = getQnnPluginEpLibraryPath()
        env.registerExecutionProviderLibrary("QNNExecutionProvider", libraryPath)
        registered = true
        Log.i(TAG, "Registered QNN plugin EP library: $libraryPath")
    }

    /** LD_LIBRARY_PATH + ADSP_LIBRARY_PATH, before any QNN session opens. */
    fun configureNativeEnvironment(context: Context) {
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        runCatching {
            val current = System.getenv("LD_LIBRARY_PATH").orEmpty()
            if (!current.contains(nativeLibDir)) {
                Os.setenv("LD_LIBRARY_PATH", if (current.isBlank()) nativeLibDir else "$nativeLibDir:$current", true)
            }
        }
        runCatching {
            val adsp = listOf(
                nativeLibDir,
                "/odm/lib/rfsa/adsp",
                "/vendor/lib/rfsa/adsp",
                "/system/lib/rfsa/adsp",
                "/system/vendor/lib/rfsa/adsp",
                "/vendor/dsp/cdsp",
                "/vendor/dsp",
                "/dsp",
            ).joinToString(";")
            Os.setenv("ADSP_LIBRARY_PATH", adsp, true)
        }
    }

    fun createSession(context: Context, env: OrtEnvironment, file: File): OrtSession {
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        val qnnDevices = env.epDevices.filter { it.epName == getQnnPluginEpName() }
        if (qnnDevices.isEmpty()) {
            throw IllegalStateException("QNN plugin EP advertised no devices — is this a Snapdragon device?")
        }
        val htpPath = File(nativeLibDir, "libQnnHtp.so")
        val attempts = buildList {
            if (htpPath.exists()) add(mapOf("backend_path" to htpPath.absolutePath))
            add(mapOf("backend_type" to "htp"))
        }
        var lastError: Exception? = null
        for (backend in attempts) {
            val opts = OrtSession.SessionOptions()
            opts.setSessionLogLevel(ai.onnxruntime.OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO)
            opts.setIntraOpNumThreads(4)
            opts.setInterOpNumThreads(1)
            try {
                opts.addExecutionProvider(qnnDevices, backend + ("htp_performance_mode" to "burst"))
                val session = env.createSession(file.absolutePath, opts)
                Log.i(TAG, "Session ${file.name} created with $backend")
                return session
            } catch (e: Exception) {
                Log.w(TAG, "Session ${file.name} failed with $backend: ${e.message}")
                runCatching { opts.close() }
                lastError = e
            }
        }
        throw lastError ?: IllegalStateException("Could not create session for ${file.name}")
    }
}
