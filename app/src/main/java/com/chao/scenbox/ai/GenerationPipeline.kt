package com.chao.scenbox.ai

import android.graphics.Bitmap
import com.chao.scenbox.scene.Scene
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong

/**
 * Rough -> refining -> detailed, with cancellation on scene edits.
 *
 * State machine (mirrors the web app, which Chao approved):
 *   IDLE -> ROUGH (preview after step 4, ~0.8 s lab time) -> REFINING (more steps, labelled
 *   stages) -> DETAILED (full pass, Full detail button; auto-detail
 *   after stillness is not implemented yet)
 *   Any scene edit (box move/rotate/lift/resize, add/delete/duplicate)
 *   -> cancel current job, back to ROUGH.
 *   Camera-only changes (orbit/pan/zoom/twist) do NOT cancel the
 *   scene — only the viewpoint moved — but the hint image is
 *   re-rendered from the new camera, so in practice a camera move
 *   restarts at ROUGH too. The UI flags this as "view changed".
 *
 * The pipeline owns no model code; it drives a [DiffusionEngine].
 * The UI observes [state] (a StateFlow) for the stage badge, the
 * stage label, step progress and the latest preview bitmap.
 *
 * If the engine is not ready (models missing / failed to load), the
 * pipeline stays IDLE and does nothing — the status bar in the UI
 * already explains why. Generation only starts from an explicit
 * [generate] call or a scene/camera edit while the engine is ready.
 */
class GenerationPipeline(
    private val engine: DiffusionEngine,
    private val scope: CoroutineScope,
) {
    data class PipelineUiState(
        val stage: GenerationStage = GenerationStage.IDLE,
        val stageLabel: String = "",
        val step: Int = 0,
        val totalSteps: Int = 0,
        val preview: Bitmap? = null,
        val error: String? = null,
    )

    private val _state = MutableStateFlow(PipelineUiState())
    val state: StateFlow<PipelineUiState> = _state.asStateFlow()

    /** Current stage, for callers that do not observe the flow. */
    val stage: GenerationStage get() = _state.value.stage

    /** True while a generation is running (rough or refining). */
    val isGenerating: Boolean
        get() = stage == GenerationStage.ROUGH || stage == GenerationStage.REFINING

    private var job: Job? = null

    /**
     * Only one generation may touch the engine at a time. Cancelling a
     * job does NOT stop it instantly: the blocking ORT call it is in
     * (a UNet / ControlNet / VAE run) finishes first, and only then
     * does ensureActive() throw. Without this lock a box drag started
     * a second run while the first was still inside that call — both
     * runs then shared the engine's one DiffusionScheduler (corrupting
     * its multistep history) and competed for the NPU.
     */
    private val engineLock = Mutex()

    /**
     * Bumped on every start / stop. Progress and errors from an older
     * run are dropped, so a cancelled run that is still finishing its
     * last step can't overwrite the new run's stage or preview.
     */
    private val generation = AtomicLong(0)

    val stageLabels = listOf(
        "Composition", "Stone texture", "Roofs",
        "Waterfalls", "Lanterns", "Mist",
    )

    /** Explicit Generate button. Starts a refining run (12 steps). */
    fun generate(scene: Scene) {
        start(fullDetail = false, makeRequest = sceneRequest(scene))
    }

    // --- Source-agnostic entry points (used by the sketch pad) ---------
    // makeRequest runs off the main thread, so it must only read an
    // immutable snapshot (the sketch pad passes its current Sketch).

    /** Generate button: a 12-step refining run. */
    fun generate(makeRequest: () -> GenerationRequest) {
        start(fullDetail = false, makeRequest = makeRequest)
    }

    /** Any edit (stroke / label / style): restart at rough. */
    fun restartRough(label: String, makeRequest: () -> GenerationRequest) {
        if (!engine.isReady) return
        _state.update { it.copy(stage = GenerationStage.ROUGH, stageLabel = label, error = null) }
        start(fullDetail = false, makeRequest = makeRequest)
    }

    /** Full detail button: a 20-step run. */
    fun requestFullDetail(makeRequest: () -> GenerationRequest) {
        if (!engine.isReady) return
        start(fullDetail = true, makeRequest = makeRequest)
    }

    private fun sceneRequest(scene: Scene): () -> GenerationRequest = {
        GenerationRequest(
            scene = scene,
            cannyHint = ControlNetConditioning.renderHint(scene),
            prompt = ControlNetConditioning.buildPrompt(scene, scene.style),
        )
    }

    /** Called on every scene edit. Cancels refining, restarts at rough. */
    fun onSceneChanged(scene: Scene) {
        if (!engine.isReady) return
        _state.update { it.copy(stage = GenerationStage.ROUGH, stageLabel = "Rough sketch", error = null) }
        start(fullDetail = false, makeRequest = sceneRequest(scene))
    }

    /** Called on camera-only change. Restarts rough (new viewpoint). */
    fun onCameraChanged(scene: Scene) {
        if (!engine.isReady) return
        _state.update { it.copy(stage = GenerationStage.ROUGH, stageLabel = "View changed — rough sketch", error = null) }
        start(fullDetail = false, makeRequest = sceneRequest(scene))
    }

    fun requestFullDetail(scene: Scene) {
        if (!engine.isReady) return
        start(fullDetail = true, makeRequest = sceneRequest(scene))
    }

    fun stopRefining() {
        generation.incrementAndGet()
        job?.cancel()
        _state.update { it.copy(stage = GenerationStage.STOPPED, stageLabel = "Stopped") }
    }

    private fun start(fullDetail: Boolean, makeRequest: () -> GenerationRequest) {
        val token = generation.incrementAndGet()
        if (!engine.isReady) {
            _state.update {
                it.copy(stage = GenerationStage.ERROR, error = engine.statusMessage)
            }
            return
        }
        job?.cancel()
        job = scope.launch {
            try {
                // Hint render is CPU work (projection / Canny / stroke
                // raster): keep it off the main thread. Done before
                // taking the lock so it overlaps the previous run's
                // last step.
                val request = withContext(Dispatchers.Default) { makeRequest() }
                // Waits (cancellably) for any previous run to fully stop.
                engineLock.withLock {
                    if (generation.get() != token) return@withLock
                    engine.generate(
                        request = request,
                        roughSteps = 4,
                        fullSteps = if (fullDetail) 20 else 12,
                    ) { progress ->
                        if (generation.get() != token) return@generate
                        _state.update {
                            it.copy(
                                stage = progress.stage,
                                stageLabel = progress.stageLabel,
                                step = progress.step,
                                totalSteps = progress.totalSteps,
                                preview = progress.preview ?: it.preview,
                                error = null,
                            )
                        }
                    }
                }
                // generate() already emits DETAILED on its final step.
            } catch (e: Exception) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                if (generation.get() != token) return@launch
                _state.update {
                    it.copy(
                        stage = GenerationStage.ERROR,
                        stageLabel = "Failed",
                        error = e.message ?: e.javaClass.simpleName,
                    )
                }
            }
        }
    }
}
