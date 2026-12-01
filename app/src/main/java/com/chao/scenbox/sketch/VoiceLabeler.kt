package com.chao.scenbox.sketch

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log

/**
 * Spoken labels ("white pillars", "stairs") via Android's own speech
 * recogniser — no extra model, no account.
 *
 * Offline first: on Android 12+ it uses the ON-DEVICE recogniser when the
 * phone/tablet has one for the language (Pixel/most recent Xiaomi do,
 * once the offline language pack is downloaded). Otherwise it falls back
 * to the normal recogniser with EXTRA_PREFER_OFFLINE, which stays offline
 * when an offline pack exists and may use the network when it doesn't.
 * [mode] says which one is in use so the UI can be honest about it.
 *
 * Must be created and used on the main thread (SpeechRecognizer rule).
 * Needs RECORD_AUDIO, requested by the screen before [listen].
 */
class VoiceLabeler(private val context: Context) {

    enum class Mode { ON_DEVICE, PREFER_OFFLINE, UNAVAILABLE }

    val mode: Mode = when {
        Build.VERSION.SDK_INT >= 31 &&
            SpeechRecognizer.isOnDeviceRecognitionAvailable(context) -> Mode.ON_DEVICE
        SpeechRecognizer.isRecognitionAvailable(context) -> Mode.PREFER_OFFLINE
        else -> Mode.UNAVAILABLE
    }

    private var recognizer: SpeechRecognizer? = null
    private var onDeviceFailed = false

    /**
     * Listen for one phrase. [onPartial] streams words as they're heard,
     * [onResult] gets the final text, [onError] a human-readable reason.
     */
    fun listen(
        onPartial: (String) -> Unit,
        onResult: (String) -> Unit,
        onError: (String) -> Unit,
    ) {
        stop()
        if (mode == Mode.UNAVAILABLE) {
            onError("No speech recogniser on this device — type the label instead.")
            return
        }
        val useOnDevice = mode == Mode.ON_DEVICE && !onDeviceFailed && Build.VERSION.SDK_INT >= 31
        val rec = if (useOnDevice) {
            SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        } else {
            SpeechRecognizer.createSpeechRecognizer(context)
        }
        recognizer = rec
        rec.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) = Unit
            override fun onBeginningOfSpeech() = Unit
            override fun onRmsChanged(rmsdB: Float) = Unit
            override fun onBufferReceived(buffer: ByteArray?) = Unit
            override fun onEndOfSpeech() = Unit
            override fun onEvent(eventType: Int, params: Bundle?) = Unit

            override fun onPartialResults(partialResults: Bundle?) {
                firstText(partialResults)?.let(onPartial)
            }

            override fun onResults(results: Bundle?) {
                val text = firstText(results)
                stop()
                if (text.isNullOrBlank()) onError("Didn't catch that — try again or type it.")
                else onResult(text)
            }

            override fun onError(error: Int) {
                stop()
                // On-device pack missing for this language: remember it
                // and fall back to the regular recogniser next time.
                if (useOnDevice && (error == ERROR_LANGUAGE_NOT_SUPPORTED || error == ERROR_LANGUAGE_UNAVAILABLE)) {
                    onDeviceFailed = true
                }
                onError(describe(error, useOnDevice))
            }
        })
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
        }
        try {
            rec.startListening(intent)
        } catch (e: Exception) {
            Log.w(TAG, "startListening failed", e)
            stop()
            onError("Couldn't start the microphone: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    fun stop() {
        recognizer?.let {
            runCatching { it.cancel() }
            runCatching { it.destroy() }
        }
        recognizer = null
    }

    private fun firstText(bundle: Bundle?): String? =
        bundle?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()

    private fun describe(error: Int, onDevice: Boolean): String = when (error) {
        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
            "Didn't catch that — try again or type it."
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
            "Microphone permission is off — allow it in Settings, or type the label."
        SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
            "Speech needs the network here — download the offline English speech pack " +
                "(Settings › speech / voice input), or type the label."
        ERROR_LANGUAGE_NOT_SUPPORTED, ERROR_LANGUAGE_UNAVAILABLE ->
            if (onDevice) "Offline speech pack for this language isn't installed yet — tap the mic again to use the standard recogniser, or type it."
            else "Speech language not available — type the label."
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Recogniser busy — tap the mic again."
        else -> "Speech error $error — try again or type it."
    }

    private companion object {
        const val TAG = "VoiceLabeler"
        // SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED / _UNAVAILABLE (API 31);
        // literal values so minSdk 28 builds don't reference the new fields.
        const val ERROR_LANGUAGE_NOT_SUPPORTED = 12
        const val ERROR_LANGUAGE_UNAVAILABLE = 13
    }
}
