package com.chao.scenbox.ai

import com.chao.scenbox.scene.Scene
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/**
 * Rough -> refining -> detailed, with cancellation on scene edits.
 *
 * State machine (mirrors the web app, which Chao approved):
 *   IDLE -> ROUGH (1-4 steps, ~1-2 s) -> REFINING (more steps, labelled
 *   stages) -> DETAILED (full pass, button or auto after stillness)
 *   Any scene edit (box move/rotate/lift/resize, add/delete/duplicate)
 *   -> cancel current job, back to ROUGH.
 *   Camera-only changes (orbit/pan/zoom/twist) do NOT cancel — the
 *   scene is unchanged, only the viewpoint moved. (The hint image is
 *   re-rendered from the new camera, so in practice a camera move
 *   restarts at ROUGH too — flag this in the UI as "view changed".)
 *
 * The pipeline owns no model code; it drives a [DiffusionEngine].
 */
class GenerationPipeline(
    private val engine: DiffusionEngine,
    private val scope: CoroutineScope,
) {
    var stage: GenerationStage = GenerationStage.IDLE
        private set

    private var job: Job? = null

    val stageLabels = listOf(
        "Composition", "Stone texture", "Roofs",
        "Waterfalls", "Lanterns", "Mist",
    )

    /** Called on every scene edit. Cancels refining, restarts at rough. */
    fun onSceneChanged(scene: Scene) {
        job?.cancel()
        stage = GenerationStage.ROUGH
        start(scene, fullDetail = false)
    }

    /** Called on camera-only change. Restarts rough (new viewpoint). */
    fun onCameraChanged(scene: Scene) {
        job?.cancel()
        stage = GenerationStage.ROUGH
        start(scene, fullDetail = false)
    }

    fun requestFullDetail(scene: Scene) {
        job?.cancel()
        start(scene, fullDetail = true)
    }

    fun stopRefining() {
        job?.cancel()
        stage = GenerationStage.STOPPED
    }

    private fun start(scene: Scene, fullDetail: Boolean) {
        if (!engine.isReady) {
            stage = GenerationStage.ERROR
            return
        }
        job = scope.launch {
            try {
                val hint = ControlNetConditioning.renderHint(scene)
                val request = GenerationRequest(
                    scene = scene,
                    cannyHint = hint,
                    prompt = ControlNetConditioning.buildPrompt(scene, scene.style),
                )
                engine.generate(
                    request = request,
                    roughSteps = 4,
                    fullSteps = if (fullDetail) 20 else 12,
                ) { progress ->
                    stage = progress.stage
                    // UI observes stage + progress.preview via a StateFlow
                    // in the ViewModel (see ui/EditorScreen.kt TODO).
                }
                stage = GenerationStage.DETAILED
            } catch (e: Exception) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                stage = GenerationStage.ERROR
            }
        }
    }
}
