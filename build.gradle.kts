// Top-level build file — Scene Box (native Android, Xiaomi Pad 8 Pro target).
// See README.md before changing versions: SceneView 4.18.0 is pinned
// deliberately (AGP 8 / compileSdk 34 / Kotlin 2.0). Newer SceneView 4.7x
// needs AGP 9.4+, compileSdk 37, Kotlin 2.3 — upgrade only on a machine
// that actually has that toolchain.
plugins {
    id("com.android.application") version "8.5.2" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21" apply false
}
