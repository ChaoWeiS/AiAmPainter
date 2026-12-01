plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.chao.scenbox"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.chao.scenbox"
        minSdk = 28          // SceneView needs 24+; 28 keeps modern Compose + Vulkan sane
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0-scaffold"
        // Filament / SceneView need a decent heap for 512x512 latents + 3D.
        // The Pad 8 Pro has 12 GB RAM; the NPU pipeline is the real limit, not this.
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
    packaging {
        jniLibs {
            // The Hexagon DSP loader needs real .so files, not APK-mmapped ones.
            useLegacyPackaging = true
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.09.00")
    implementation(composeBom)
    androidTestImplementation(composeBom)
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.2")
    implementation("androidx.documentfile:documentfile:1.0.1")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.5")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.5")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    // --- 3D: SceneView (Google Filament under the hood, Compose-native) ---
    // Chosen over raw Filament (~1000 lines to render a cube), Unity
    // (50 MB+ runtime, no Compose), and Sceneform (deprecated 2021).
    // SceneView gives CubeNode primitives, a scene graph, and PBR lighting
    // in a few lines, and the app's boxes ARE cubes — no glTF assets needed.
    // Pinned to 4.18.0: the newest release that builds on AGP 8.6 /
    // compileSdk 35 / Kotlin 2.2. Newer 4.7x needs AGP 9.4+, SDK 37, Kotlin 2.3.
    implementation("io.github.sceneview:sceneview:4.18.0")

    // --- AI: ONNX Runtime Android with QNN execution provider ---
    // The QNN AAR bundles only libonnxruntime.so (no QNN libs), so the
    // Qualcomm QNN runtime below supplies libQnnHtp.so + FastRPC libs.
    // Versions verified in public NPU projects (see docs/MODELS.md).
    // TODO: verify these resolve on the build machine before first build.
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0")
    implementation("com.qualcomm.qti:qnn-runtime:2.51.0")

    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}
