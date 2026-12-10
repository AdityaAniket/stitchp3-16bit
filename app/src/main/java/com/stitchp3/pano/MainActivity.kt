package com.stitchp3.pano

import android.net.Uri
import android.os.Bundle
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
import java.io.File
import kotlin.math.roundToInt

enum class ProjectionMode(val label: String) {
    AUTO("AUTO"),
    EQUIRECTANGULAR("EQUIRECT"),
    CYLINDRICAL("CYLINDRICAL"),
    PLANAR("PLANAR")
}

class MainActivity : ComponentActivity() {
    companion object {
        init {
            System.loadLibrary("stitchp3_native")
        }
    }

    external fun nativePipelineStatus(): String
    external fun nativeWriteTestPatternP3Png(outPath: String): String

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
                        engineStatus = engineStatus,
                        exportDir = exportDir,
                        onExportTestP3 = { path -> nativeWriteTestPatternP3Png(path) }
                    )
                }
            }
        }
    }
}

@Composable
fun StitchP3Screen(
    engineStatus: String,
    exportDir: File,
    onExportTestP3: (String) -> String
) {
    var selectedUris by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var projection by remember { mutableStateOf(ProjectionMode.AUTO) }
    var blendingStrength by remember { mutableFloatStateOf(0.85f) }
    var exposureBalanceStrength by remember { mutableFloatStateOf(0.80f) }
    var antiGhosting by remember { mutableStateOf(true) }
    var autoStraighten by remember { mutableStateOf(true) }
    var autoCrop by remember { mutableStateOf(true) }
    var autoLensCalib by remember { mutableStateOf(true) }
    var maxMegapixels by remember { mutableFloatStateOf(1000f) }
    var statusLog by remember { mutableStateOf("READY // SELECT 2+ FRAMES OR TEST 16-BIT P3 PNG") }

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
        // Header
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

        // Source Selection Card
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

        // Projection Selector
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
                                .clickable { projection = mode }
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

        // Sliders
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

        // Toggles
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

        // Action Buttons
        Button(
            onClick = {
                val outFile = File(exportDir, "stitchp3_16bit_p3_test.png").absolutePath
                statusLog = onExportTestP3(outFile)
            },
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
                text = "VERIFY 16-BIT DISPLAY P3 PNG ENCODER",
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold
            )
        }

        OutlinedButton(
            onClick = {
                statusLog = if (selectedUris.size < 2) {
                    "ERROR // SELECT 2+ IMAGES FOR STITCHING (STEP C NEXT)"
                } else {
                    "READY FOR STEP C STITCH ENGINE // ${selectedUris.size} FRAMES SELECTED"
                }
            },
            shape = RoundedCornerShape(6.dp),
            border = BorderStroke(1.dp, Color(0xFF3A3A3A)),
            modifier = Modifier
                .fillMaxWidth()
                .height(46.dp)
        ) {
            Text(
                text = "STITCH PANORAMA (STEP C)",
                color = Color.White,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold
            )
        }

        // Status Console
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
