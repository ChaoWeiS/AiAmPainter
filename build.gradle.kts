// Top-level build file — Scene Box (native Android, Xiaomi Pad 8 Pro target).
// See README.md before changing versions: SceneView 4.18.0 is pinned
// deliberately (AGP 8.6 / compileSdk 35 / Kotlin 2.2). Newer SceneView 4.7x
// needs AGP 9.4+, compileSdk 37, Kotlin 2.3 — upgrade only on a machine
// that actually has that toolchain.
// AGP bumped 8.5.2 -> 8.6.1: Compose / lifecycle deps resolved by the
// BOM now require AGP 8.6.0+ and compileSdk 35 (checkDebugAarMetadata).
// Kotlin bumped 2.0.21 -> 2.2.0: Kotlin 2.0.21's K2 compiler crashes with
// "FileAnalysisException ... source must not be null" (FirIncompatible-
// ClassExpressionChecker) while analysing MainActivity.onCreate — a known
// 2.0.21 bug triggered by libraries compiled with newer Kotlin metadata
// (Compose UI 1.11.x / material3 1.4.0, pulled in transitively). Bumping
// KGP to 2.2.0 is the confirmed fix for this exact error. Per the
// official Kotlin table, KGP 2.2.0 is tested with Gradle 7.6.3-8.14 and
// AGP 7.3.1-8.10.0, so Gradle 8.7 / AGP 8.6.1 stay as they are.
plugins {
    id("com.android.application") version "8.6.1" apply false
    id("org.jetbrains.kotlin.android") version "2.2.0" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.0" apply false
}
