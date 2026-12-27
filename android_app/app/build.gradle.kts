plugins {
    id("com.android.application")
}

android {
    namespace = "org.airawat.heytia"
    compileSdk = 36

    defaultConfig {
        applicationId = "org.airawat.heytia.recallv6"
        minSdk = 26
        targetSdk = 36
        versionCode = 6
        versionName = "6.0-evaluation"
        manifestPlaceholders["appLabel"] = "Hey Tia Recall V6"

        val targetAbi = providers.gradleProperty("targetAbi").orNull
        if (targetAbi != null) {
            require(targetAbi in setOf("arm64-v8a", "armeabi-v7a", "x86", "x86_64")) {
                "Unsupported targetAbi: $targetAbi"
            }
            ndk {
                abiFilters += targetAbi
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        resources.excludes += setOf("META-INF/LICENSE*", "META-INF/NOTICE*")
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}
