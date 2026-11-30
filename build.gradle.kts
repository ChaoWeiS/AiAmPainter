// Top-level build file — Scene Box (native Android, Xiaomi Pad 8 Pro target).
// See README.md before changing versions: SceneView 4.18.0 is pinned
// deliberately (AGP 8.6 / compileSdk 35 / Kotlin 2.0). Newer SceneView 4.7x
// needs AGP 9.4+, compileSdk 37, Kotlin 2.3 — upgrade only on a machine
// that actually has that toolchain.
// AGP bumped 8.5.2 -> 8.6.1: Compose / lifecycle deps resolved by the
// BOM now require AGP 8.6.0+ and compileSdk 35 (checkDebugAarMetadata).
plugins {
    id("com.android.application") version "8.6.1" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21" apply false
}
