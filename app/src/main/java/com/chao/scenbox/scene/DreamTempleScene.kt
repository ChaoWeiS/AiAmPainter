package com.chao.scenbox.scene

/**
 * Default scene, rebuilt from Chao's annotated reference image
 * (dream-temple floating islands, yellow bounding boxes drawn by hand):
 *
 * - 4 floating islands: bottom-left (pavilion), bottom-right (pavilion
 *   + waterfalls), middle, far top-left (small)
 * - 5 tall thin carved stone monoliths across the top
 * - Pavilions sitting on the islands, waterfalls off the island edges,
 *   a sea of clouds below
 * - Details (CLOSE zoom only): pines, lanterns, small shrine
 *
 * Coordinates are scene units, Y up. These are approximate placements
 * matching the web prototype's default scene — exact numbers are tuned
 * on-device against the preview, not gospel. The web app's scene data
 * is client-only (no server actions), so this is a faithful rebuild
 * from the handoff description + the annotated image, not a copy.
 */
object DreamTempleScene {

    fun build(): Scene {
        val objects = listOf(
            // --- FAR: big masses ---
            SceneObject("island-bl", "Left island", ObjectKind.ISLAND, DetailLevel.FAR,
                Vec3(-9f, 0f, 2f), Vec3(9f, 4f, 7f),
                paintHint = "floating rocky island, mossy top, pavilion on top"),
            SceneObject("island-br", "Right island", ObjectKind.ISLAND, DetailLevel.FAR,
                Vec3(9f, -1f, 0f), Vec3(11f, 5f, 8f),
                paintHint = "large floating rocky island, waterfalls off its edge"),
            SceneObject("island-mid", "Middle island", ObjectKind.ISLAND, DetailLevel.FAR,
                Vec3(0f, 3f, -4f), Vec3(7f, 3.5f, 6f),
                paintHint = "middle floating island, small pavilion"),
            SceneObject("island-far", "Far island", ObjectKind.ISLAND, DetailLevel.FAR,
                Vec3(-13f, 5f, -9f), Vec3(5f, 2.5f, 4f),
                paintHint = "small distant floating island in mist"),
            SceneObject("mono-1", "Monolith 1", ObjectKind.MONOLITH, DetailLevel.FAR,
                Vec3(-6f, 9f, -2f), Vec3(1.6f, 9f, 1.6f),
                paintHint = "tall carved stone monolith, swirling patterns"),
            SceneObject("mono-2", "Monolith 2", ObjectKind.MONOLITH, DetailLevel.FAR,
                Vec3(-1f, 10f, -6f), Vec3(1.4f, 8f, 1.4f),
                paintHint = "tall carved stone monolith, distant, in mist"),
            SceneObject("mono-3", "Monolith 3", ObjectKind.MONOLITH, DetailLevel.FAR,
                Vec3(4f, 10f, -3f), Vec3(1.8f, 10f, 1.8f),
                paintHint = "tall carved stone monolith, swirling patterns"),
            SceneObject("mono-4", "Monolith 4", ObjectKind.MONOLITH, DetailLevel.FAR,
                Vec3(9f, 11f, -2f), Vec3(2f, 11f, 2f),
                paintHint = "tallest carved stone monolith, moss on top"),
            SceneObject("mono-5", "Monolith 5", ObjectKind.MONOLITH, DetailLevel.FAR,
                Vec3(14f, 9f, -5f), Vec3(1.5f, 8f, 1.5f),
                paintHint = "tall carved stone monolith, far right"),
            SceneObject("clouds", "Cloud sea", ObjectKind.CLOUD_SEA, DetailLevel.FAR,
                Vec3(0f, -6f, 0f), Vec3(40f, 3f, 30f),
                paintHint = "sea of clouds below, soft white mist"),

            // --- MID: buildings ---
            SceneObject("pav-bl", "Left pavilion", ObjectKind.PAVILION, DetailLevel.MID,
                Vec3(-9f, 3.2f, 2f), Vec3(4f, 2.4f, 3.5f), parentId = "island-bl",
                paintHint = "Chinese pavilion, curved dark tile roof, red pillars"),
            SceneObject("pav-br", "Right pavilion", ObjectKind.PAVILION, DetailLevel.MID,
                Vec3(10f, 2.6f, 1f), Vec3(4.5f, 2.6f, 4f), parentId = "island-br",
                paintHint = "Chinese pavilion, curved dark tile roof, red pillars"),
            SceneObject("pav-mid", "Middle pavilion", ObjectKind.PAVILION, DetailLevel.MID,
                Vec3(0f, 5.6f, -4f), Vec3(3.5f, 2.2f, 3f), parentId = "island-mid",
                paintHint = "small Chinese pavilion on middle island"),
            SceneObject("fall-br", "Right waterfall", ObjectKind.WATERFALL, DetailLevel.MID,
                Vec3(7f, -2f, 3f), Vec3(2f, 6f, 0.6f), parentId = "island-br",
                paintHint = "waterfall cascading off island edge into clouds"),
            SceneObject("fall-mid", "Middle waterfall", ObjectKind.WATERFALL, DetailLevel.MID,
                Vec3(-2f, 1f, -1f), Vec3(1.6f, 5f, 0.6f), parentId = "island-mid",
                paintHint = "waterfall cascading off middle island"),

            // --- CLOSE: details ---
            SceneObject("pine-bl", "Pine, left island", ObjectKind.PINE, DetailLevel.CLOSE,
                Vec3(-12f, 3f, 4f), Vec3(1.5f, 2.5f, 1.5f), parentId = "island-bl",
                paintHint = "windswept pine tree"),
            SceneObject("pine-br", "Pine, right island", ObjectKind.PINE, DetailLevel.CLOSE,
                Vec3(13f, 2.5f, -2f), Vec3(1.5f, 2.5f, 1.5f), parentId = "island-br",
                paintHint = "windswept pine tree"),
            SceneObject("lantern-1", "Lantern 1", ObjectKind.LANTERN, DetailLevel.CLOSE,
                Vec3(-5f, 1f, 5f), Vec3(0.6f, 0.9f, 0.6f),
                paintHint = "glowing paper lantern, warm orange"),
            SceneObject("lantern-2", "Lantern 2", ObjectKind.LANTERN, DetailLevel.CLOSE,
                Vec3(6f, 0f, 5f), Vec3(0.6f, 0.9f, 0.6f),
                paintHint = "glowing paper lantern, warm orange"),
            SceneObject("shrine-mid", "Small shrine", ObjectKind.SHRINE, DetailLevel.CLOSE,
                Vec3(2f, 5.4f, -5f), Vec3(1.2f, 1.2f, 1.2f), parentId = "island-mid",
                paintHint = "small stone shrine"),
        )
        // Parent links above are hand-set for the default scene. In the
        // editor, Grouping.computeParent() re-derives them after any move.
        return Scene(name = "Dream Temple", objects = objects)
    }
}
