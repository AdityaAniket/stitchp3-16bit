package com.stitchp3.pano

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class ProjectionMode(val label: String, val nativeCode: Int) {
    AUTO("AUTO", 0),
    EQUIRECTANGULAR("EQUIRECT", 1),
    CYLINDRICAL("CYLINDRICAL", 2),
    PLANAR("PLANAR", 3)
}

class MainActivity : ComponentActivity() {
    companion object {
        init {
            System.loadLibrary("stitchp3_native")
        }
    }

    external fun nativePipelineStatus(): String
    external fun nativeWriteTestPatternP3Png(outPath: String): String
    external fun nativeStitchPanorama(
        widths: IntArray,
        heights: IntArray,
        rgb16Buffers: Array<IntArray>,
        projectionMode: Int,
        blendingStrength: Float,
        exposureBalanceStrength: Float,
        antiGhosting: Boolean,
        autoStraighten: Boolean,
        autoCrop: Boolean,
        autoLensCalib: Boolean,
        maxMegapixels: Int,
        outPath: String
    ): String

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val engineStatus = nativePipelineStatus()
        val exportDir = (getExternalFilesDir(null) ?: filesDir).apply { mkdirs() }

        setContent {
            val darkScheme = darkColorScheme(
                primary = Color.White,
                onPrimary = Color.Black,
                background = Color.Black,
                surface = Color(0xFF0C0C0C),
                onBackground = Color.White,
                onSurface = Color.White,
                outline = Color(0xFF2A2A2A)
            )

            MaterialTheme(colorScheme = darkScheme) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = Color.Black
                ) {
                    StitchP3Screen(
                        appContext = applicationContext,
                        engineStatus = engineStatus,
                        exportDir = exportDir,
                        onExportTestP3 = { path -> nativeWriteTestPatternP3Png(path) },
                        onStitchFrames = { w, h, bufs, proj, blend, expBal, seam, str, crop, lens, maxMp, outPath ->
                            nativeStitchPanorama(
                                w, h, bufs, proj, blend, expBal, seam, str, crop, lens, maxMp, outPath
                            )
                        }
                    )
                }
            }
        }
    }
}

private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
    val matrix = Matrix()
    when (orientation) {
        ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
        ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
        ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
        else -> return bitmap
    }
    return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true).also {
        if (it !== bitmap) bitmap.recycle()
    }
}

private fun publishPngToGallery(context: Context, sourceFile: File, displayName: String): Boolean {
    if (!sourceFile.exists() || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
    val values = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
        put(MediaStore.Images.Media.MIME_TYPE, "image/png")
        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/StitchP3")
        put(MediaStore.Images.Media.IS_PENDING, 1)
    }
    val resolver = context.contentResolver
    val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return false
    return try {
        resolver.openOutputStream(uri)?.use { out ->
            FileInputStream(sourceFile).use { inp -> inp.copyTo(out) }
        }
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        true
    } catch (_: Exception) {
        false
    }
}

private fun decodeUriToRgb16Buffer(context: Context, uri: Uri, maxSidePx: Int = 2048): Triple<Int, Int, IntArray>? {
    val orientation = try {
        context.contentResolver.openInputStream(uri)?.use { input ->
            ExifInterface(input).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL
    } catch (_: Exception) {
        ExifInterface.ORIENTATION_NORMAL
    }

    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    context.contentResolver.openInputStream(uri)?.use { input ->
        BitmapFactory.decodeStream(input, null, bounds)
    }
    val srcW = bounds.outWidth
    val srcH = bounds.outHeight
    if (srcW <= 0 || srcH <= 0) return null

    var sampleSize = 1
    while (max(srcW / sampleSize, srcH / sampleSize) > maxSidePx) {
        sampleSize *= 2
    }

    val decodeOpts = BitmapFactory.Options().apply {
        inSampleSize = sampleSize
        inPreferredColorSpace = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ColorSpace.get(ColorSpace.Named.DISPLAY_P3)
        } else {
            null
        }
    }

    val rawBitmap: Bitmap = context.contentResolver.openInputStream(uri)?.use { input ->
        BitmapFactory.decodeStream(input, null, decodeOpts)
    } ?: return null

    val orientedBitmap = applyExifOrientation(rawBitmap, orientation)
    val argbBitmap = if (orientedBitmap.config == Bitmap.Config.ARGB_8888) {
        orientedBitmap
    } else {
        orientedBitmap.copy(Bitmap.Config.ARGB_8888, false).also { orientedBitmap.recycle() }
    }

    val w = argbBitmap.width
    val h = argbBitmap.height
    // getPixels() converts to sRGB; copyPixelsToBuffer keeps the Display P3 values
    val stride = argbBitmap.rowBytes
    val buf = java.nio.ByteBuffer.allocate(stride * h)
    argbBitmap.copyPixelsToBuffer(buf)
    argbBitmap.recycle()
    val px = buf.array()
    val rgb16 = IntArray(w * h * 3)
    var dst = 0
    for (y in 0 until h) for (x in 0 until w) {
        val i = y * stride + x * 4
        for (c in 0..2) rgb16[dst++] = (px[i + c].toInt() and 0xFF) * 257
    }
    return Triple(w, h, rgb16)
}

@Composable
fun StitchP3Screen(
    appContext: Context,
    engineStatus: String,
    exportDir: File,
    onExportTestP3: (String) -> String,
    onStitchFrames: (
        IntArray,
        IntArray,
        Array<IntArray>,
        Int,
        Float,
        Float,
        Boolean,
        Boolean,
        Boolean,
        Boolean,
        Int,
        String
    ) -> String
) {
    val scope = rememberCoroutineScope()
    var selectedUris by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var projection by remember { mutableStateOf(ProjectionMode.AUTO) }
    var blendingStrength by remember { mutableFloatStateOf(0.85f) }
    var exposureBalanceStrength by remember { mutableFloatStateOf(0.80f) }
    var antiGhosting by remember { mutableStateOf(true) }
    var autoStraighten by remember { mutableStateOf(true) }
    var autoCrop by remember { mutableStateOf(true) }
    var autoLensCalib by remember { mutableStateOf(true) }
    var maxMegapixels by remember { mutableFloatStateOf(1000f) }
    var isProcessing by remember { mutableStateOf(false) }
    var statusLog by remember { mutableStateOf("READY // SELECT 2+ FRAMES TO STITCH 16-BIT P3 PNG") }

    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 64)
    ) { uris ->
        if (uris.isNotEmpty()) {
            selectedUris = uris
            statusLog = "LOADED ${uris.size} FRAMES // FIXED: 16-BIT DISPLAY P3 PNG"
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .statusBarsPadding()
            .navigationBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column {
                Text(
                    text = "STITCH // P3",
                    color = Color.White,
                    fontSize = 22.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace
                )
                Text(
                    text = "16-BIT DISPLAY P3 LOSSLESS PNG",
                    color = Color(0xFF9E9E9E),
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
            Surface(
                shape = RoundedCornerShape(4.dp),
                border = BorderStroke(1.dp, Color(0xFF333333)),
                color = Color(0xFF111111)
            ) {
                Text(
                    text = "MAX ${maxMegapixels.roundToInt()} MP",
                    color = Color.White,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }
        }

        Surface(
            shape = RoundedCornerShape(8.dp),
            border = BorderStroke(1.dp, Color(0xFF262626)),
            color = Color(0xFF0A0A0A),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "INPUT FRAMES (${selectedUris.size})",
                    color = Color(0xFFB0B0B0),
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace
                )
                Button(
                    onClick = {
                        photoPicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    },
                    enabled = !isProcessing,
                    shape = RoundedCornerShape(6.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color.White,
                        contentColor = Color.Black
                    ),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = if (selectedUris.isEmpty()) "SELECT SOURCE IMAGES" else "CHANGE SOURCE IMAGES (${selectedUris.size})",
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        Surface(
            shape = RoundedCornerShape(8.dp),
            border = BorderStroke(1.dp, Color(0xFF262626)),
            color = Color(0xFF0A0A0A),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "PROJECTION GEOMETRY",
                    color = Color(0xFFB0B0B0),
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    ProjectionMode.entries.forEach { mode ->
                        val selected = projection == mode
                        Surface(
                            shape = RoundedCornerShape(6.dp),
                            border = BorderStroke(1.dp, if (selected) Color.White else Color(0xFF2A2A2A)),
                            color = if (selected) Color.White else Color.Black,
                            modifier = Modifier
                                .weight(1f)
                                .clickable(enabled = !isProcessing) { projection = mode }
                        ) {
                            Box(
                                contentAlignment = Alignment.Center,
                                modifier = Modifier.padding(vertical = 8.dp)
                            ) {
                                Text(
                                    text = mode.label,
                                    color = if (selected) Color.Black else Color.White,
                                    fontSize = 10.sp,
                                    fontWeight = FontWeight.Bold,
                                    fontFamily = FontFamily.Monospace
                                )
                            }
                        }
                    }
                }
            }
        }

        Surface(
            shape = RoundedCornerShape(8.dp),
            border = BorderStroke(1.dp, Color(0xFF262626)),
            color = Color(0xFF0A0A0A),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                SliderSetting(
                    label = "MULTI-BAND BLENDING STRENGTH",
                    valueText = "${(blendingStrength * 100).roundToInt()}%",
                    value = blendingStrength,
                    range = 0f..1f,
                    onValueChange = { blendingStrength = it }
                )
                SliderSetting(
                    label = "EXPOSURE & COLOR BALANCE",
                    valueText = "${(exposureBalanceStrength * 100).roundToInt()}%",
                    value = exposureBalanceStrength,
                    range = 0f..1f,
                    onValueChange = { exposureBalanceStrength = it }
                )
                SliderSetting(
                    label = "OUTPUT RESOLUTION CEILING",
                    valueText = "${maxMegapixels.roundToInt()} MP",
                    value = maxMegapixels,
                    range = 50f..1000f,
                    onValueChange = { maxMegapixels = it }
                )
            }
        }

        Surface(
            shape = RoundedCornerShape(8.dp),
            border = BorderStroke(1.dp, Color(0xFF262626)),
            color = Color(0xFF0A0A0A),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "QUALITY-FIRST PIPELINE MODULES",
                    color = Color(0xFFB0B0B0),
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace
                )
                ToggleSetting("SEAM DETECTION (ANTI-GHOSTING)", antiGhosting) { antiGhosting = it }
                ToggleSetting("AUTO-STRAIGHTEN HORIZON", autoStraighten) { autoStraighten = it }
                ToggleSetting("AUTO-CROP BLACK BORDERS", autoCrop) { autoCrop = it }
                ToggleSetting("AUTO-LENS DISTORTION CALIBRATION", autoLensCalib) { autoLensCalib = it }
            }
        }

        if (isProcessing) {
            LinearProgressIndicator(
                color = Color.White,
                trackColor = Color(0xFF222222),
                modifier = Modifier.fillMaxWidth()
            )
        }

        Button(
            onClick = {
                val urisSnapshot = selectedUris
                if (urisSnapshot.size < 2) {
                    statusLog = "ERROR // SELECT AT LEAST 2 OVERLAPPING IMAGES"
                    return@Button
                }
                isProcessing = true
                statusLog = "DECODING & STITCHING ${urisSnapshot.size} FRAMES..."

                val projCode = projection.nativeCode
                val blendVal = blendingStrength
                val expVal = exposureBalanceStrength
                val seamVal = antiGhosting
                val strVal = autoStraighten
                val cropVal = autoCrop
                val lensVal = autoLensCalib
                val mpCapVal = maxMegapixels.roundToInt()

                scope.launch {
                    val result = withContext(Dispatchers.Default) {
                        val perFrameCap = max(512, (sqrt(64.0 * 1e6 / urisSnapshot.size)).toInt())
                        val decoded = urisSnapshot.mapNotNull { uri ->
                            decodeUriToRgb16Buffer(appContext, uri, maxSidePx = perFrameCap)
                        }
                        if (decoded.size < 2) {
                            return@withContext "ERROR // COULD NOT DECODE AT LEAST 2 IMAGES"
                        }

                        val widths = IntArray(decoded.size) { decoded[it].first }
                        val heights = IntArray(decoded.size) { decoded[it].second }
                        val bufs = Array(decoded.size) { decoded[it].third }

                        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                        val fileName = "StitchP3_${stamp}_16bit.png"
                        val outFileObj = File(exportDir, fileName)

                        val nativeMsg = onStitchFrames(
                            widths,
                            heights,
                            bufs,
                            projCode,
                            blendVal,
                            expVal,
                            seamVal,
                            strVal,
                            cropVal,
                            lensVal,
                            mpCapVal,
                            outFileObj.absolutePath
                        )

                        if (nativeMsg.startsWith("STITCHED")) {
                            val savedGallery = publishPngToGallery(appContext, outFileObj, fileName)
                            if (savedGallery) {
                                "$nativeMsg [SAVED TO GALLERY: Pictures/StitchP3/$fileName]"
                            } else {
                                nativeMsg
                            }
                        } else {
                            nativeMsg
                        }
                    }
                    statusLog = result
                    isProcessing = false
                }
            },
            enabled = !isProcessing,
            shape = RoundedCornerShape(6.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = Color.White,
                contentColor = Color.Black
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(50.dp)
        ) {
            Text(
                text = if (isProcessing) "STITCHING 16-BIT P3 PNG..." else "STITCH & EXPORT 16-BIT P3 PNG",
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold
            )
        }

        OutlinedButton(
            onClick = {
                val outFile = File(exportDir, "stitchp3_16bit_p3_test.png").absolutePath
                statusLog = onExportTestP3(outFile)
            },
            enabled = !isProcessing,
            shape = RoundedCornerShape(6.dp),
            border = BorderStroke(1.dp, Color(0xFF3A3A3A)),
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp)
        ) {
            Text(
                text = "VERIFY 16-BIT P3 ENCODER (TEST SWEEP)",
                color = Color.White,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold
            )
        }

        Surface(
            shape = RoundedCornerShape(6.dp),
            border = BorderStroke(1.dp, Color(0xFF222222)),
            color = Color(0xFF060606),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text(
                    text = "NATIVE CORE: $engineStatus",
                    color = Color(0xFF7A7A7A),
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace
                )
                Text(
                    text = statusLog,
                    color = Color.White,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

@Composable
fun SliderSetting(
    label: String,
    valueText: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = label,
                color = Color.White,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace
            )
            Text(
                text = valueText,
                color = Color.White,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Monospace
            )
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = range,
            colors = SliderDefaults.colors(
                thumbColor = Color.White,
                activeTrackColor = Color.White,
                inactiveTrackColor = Color(0xFF2E2E2E)
            )
        )
    }
}

@Composable
fun ToggleSetting(label: String, checked: Boolean, onCheckedChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onCheckedChange(!checked) }
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            color = Color.White,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace
        )
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color.Black,
                checkedTrackColor = Color.White,
                uncheckedThumbColor = Color(0xFF888888),
                uncheckedTrackColor = Color(0xFF1C1C1C)
            )
        )
    }
}
