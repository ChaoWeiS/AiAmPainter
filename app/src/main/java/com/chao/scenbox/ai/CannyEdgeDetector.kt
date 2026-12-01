package com.chao.scenbox.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Pure-Kotlin Canny edge detector + ControlNet tensor preprocessor.
 *
 * Adapted from the verified reference implementation
 * carrycooldude/On-Device-Image-Generation (vision/CannyEdgeDetector.kt),
 * same algorithm, re-packaged for this app. No OpenCV dependency — the
 * whole detector is ~200 lines of plain Kotlin and runs on the CPU in
 * well under a second at 512x512.
 *
 * Pipeline: grayscale -> 5x5 Gaussian blur -> Sobel gradients ->
 * non-maximum suppression -> double threshold + hysteresis.
 * Thresholds here are 100 / 200, the values the scaffold doc records
 * for the Qualcomm ControlNet calibration (the reference app's defaults
 * are 80 / 180 — same ballpark; a synthetic flat render is robust to
 * either, and 100/200 keeps weak interior edges out of the hint).
 */
object CannyEdgeDetector {

    fun detectEdges(
        source: Bitmap,
        targetSize: Int = 512,
        lowThreshold: Float = 100f,
        highThreshold: Float = 200f,
    ): Bitmap {
        val scaled = centerCropResize(source, targetSize, targetSize)
        val width = scaled.width
        val height = scaled.height
        val pixels = IntArray(width * height)
        scaled.getPixels(pixels, 0, width, 0, 0, width, height)

        // 1. Grayscale [0..255]
        val gray = FloatArray(width * height)
        for (i in pixels.indices) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            gray[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        // 2. 5x5 Gaussian blur (sigma ~ 1.4)
        val blurred = gaussianBlur5x5(gray, width, height)

        // 3. Sobel gradients + magnitude + angle
        val mag = FloatArray(width * height)
        val dir = ByteArray(width * height) // 0: 0 deg, 1: 45 deg, 2: 90 deg, 3: 135 deg
        for (y in 1 until height - 1) {
            val row = y * width
            for (x in 1 until width - 1) {
                val idx = row + x
                val gx =
                    -blurred[(y - 1) * width + (x - 1)] + blurred[(y - 1) * width + (x + 1)] -
                        2f * blurred[y * width + (x - 1)] + 2f * blurred[y * width + (x + 1)] -
                        blurred[(y + 1) * width + (x - 1)] + blurred[(y + 1) * width + (x + 1)]
                val gy =
                    -blurred[(y - 1) * width + (x - 1)] - 2f * blurred[(y - 1) * width + x] - blurred[(y - 1) * width + (x + 1)] +
                        blurred[(y + 1) * width + (x - 1)] + 2f * blurred[(y + 1) * width + x] + blurred[(y + 1) * width + (x + 1)]
                mag[idx] = hypot(gx.toDouble(), gy.toDouble()).toFloat()
                var angle = Math.toDegrees(atan2(gy.toDouble(), gx.toDouble())).toFloat()
                if (angle < 0f) angle += 180f
                dir[idx] = when {
                    angle < 22.5f || angle >= 157.5f -> 0
                    angle < 67.5f -> 1
                    angle < 112.5f -> 2
                    else -> 3
                }
            }
        }

        // 4. Non-maximum suppression
        val nms = FloatArray(width * height)
        for (y in 1 until height - 1) {
            val row = y * width
            for (x in 1 until width - 1) {
                val idx = row + x
                val m = mag[idx]
                if (m <= 0f) continue
                val (n1, n2) = when (dir[idx].toInt()) {
                    0 -> mag[idx - 1] to mag[idx + 1]
                    1 -> mag[(y - 1) * width + (x + 1)] to mag[(y + 1) * width + (x - 1)]
                    2 -> mag[(y - 1) * width + x] to mag[(y + 1) * width + x]
                    else -> mag[(y - 1) * width + (x - 1)] to mag[(y + 1) * width + (x + 1)]
                }
                if (m >= n1 && m >= n2) {
                    nms[idx] = m
                }
            }
        }

        // 5. Double threshold + hysteresis tracking
        val state = ByteArray(width * height) // 0 = non-edge, 1 = weak, 2 = strong
        val stack = IntArray(width * height)
        var stackTop = 0
        val low = lowThreshold.coerceAtLeast(1f)
        val high = highThreshold.coerceAtLeast(low + 1f)
        for (i in nms.indices) {
            val v = nms[i]
            if (v >= high) {
                state[i] = 2
                stack[stackTop++] = i
            } else if (v >= low) {
                state[i] = 1
            }
        }
        while (stackTop > 0) {
            val curr = stack[--stackTop]
            val cx = curr % width
            val cy = curr / width
            for (dy in -1..1) {
                val ny = cy + dy
                if (ny <= 0 || ny >= height - 1) continue
                for (dx in -1..1) {
                    if (dx == 0 && dy == 0) continue
                    val nx = cx + dx
                    if (nx <= 0 || nx >= width - 1) continue
                    val nIdx = ny * width + nx
                    if (state[nIdx].toInt() == 1) {
                        state[nIdx] = 2
                        stack[stackTop++] = nIdx
                    }
                }
            }
        }

        val outPixels = IntArray(width * height)
        for (i in outPixels.indices) {
            outPixels[i] = if (state[i].toInt() == 2) Color.WHITE else Color.BLACK
        }
        return Bitmap.createBitmap(outPixels, width, height, Bitmap.Config.ARGB_8888)
    }

    /**
     * Converts a 512x512 Canny edge bitmap into a float array in [0, 1],
     * NHWC `[1, H, W, 3]` by default — the layout the Qualcomm
     * ControlNet `image_cond` input expects. Set [channelsFirst] for
     * NCHW `[1, 3, H, W]`.
     */
    fun bitmapToControlTensor(
        edgeBitmap: Bitmap,
        channelsFirst: Boolean,
        targetSize: Int = 512,
    ): FloatArray {
        val bmp = if (edgeBitmap.width == targetSize && edgeBitmap.height == targetSize) {
            edgeBitmap
        } else {
            Bitmap.createScaledBitmap(edgeBitmap, targetSize, targetSize, true)
        }
        val numPixels = targetSize * targetSize
        val pixels = IntArray(numPixels)
        bmp.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)
        val tensor = FloatArray(3 * numPixels)
        if (channelsFirst) {
            for (i in 0 until numPixels) {
                val c = pixels[i]
                tensor[i] = ((c shr 16) and 0xFF) / 255.0f
                tensor[numPixels + i] = ((c shr 8) and 0xFF) / 255.0f
                tensor[2 * numPixels + i] = (c and 0xFF) / 255.0f
            }
        } else {
            for (i in 0 until numPixels) {
                val c = pixels[i]
                val base = i * 3
                tensor[base] = ((c shr 16) and 0xFF) / 255.0f
                tensor[base + 1] = ((c shr 8) and 0xFF) / 255.0f
                tensor[base + 2] = (c and 0xFF) / 255.0f
            }
        }
        return tensor
    }

    fun centerCropResize(source: Bitmap, targetWidth: Int, targetHeight: Int): Bitmap {
        val srcW = source.width
        val srcH = source.height
        val size = minOf(srcW, srcH)
        val x = (srcW - size) / 2
        val y = (srcH - size) / 2
        val cropped = Bitmap.createBitmap(source, x, y, size, size)
        return if (size == targetWidth && size == targetHeight) {
            cropped
        } else {
            Bitmap.createScaledBitmap(cropped, targetWidth, targetHeight, true)
        }
    }

    private fun gaussianBlur5x5(input: FloatArray, width: Int, height: Int): FloatArray {
        // Separable 5-tap kernel [1, 4, 6, 4, 1] / 16, applied horizontally then vertically.
        val kernel = floatArrayOf(1f, 4f, 6f, 4f, 1f)
        val tmp = FloatArray(width * height)
        val out = FloatArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                var sum = 0f
                var wSum = 0f
                for (k in -2..2) {
                    val xx = (x + k).coerceIn(0, width - 1)
                    val w = kernel[k + 2]
                    sum += input[y * width + xx] * w
                    wSum += w
                }
                tmp[y * width + x] = sum / wSum
            }
        }
        for (y in 0 until height) {
            for (x in 0 until width) {
                var sum = 0f
                var wSum = 0f
                for (k in -2..2) {
                    val yy = (y + k).coerceIn(0, height - 1)
                    val w = kernel[k + 2]
                    sum += tmp[yy * width + x] * w
                    wSum += w
                }
                out[y * width + x] = sum / wSum
            }
        }
        return out
    }
}
