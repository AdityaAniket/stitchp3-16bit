package com.stitchp3.pano

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : ComponentActivity() {
    companion object {
        init { System.loadLibrary("stitchp3_native") }
    }

    external fun nativeStitchPanorama(paths: Array<String>, projection: Int, autoCrop: Boolean, outPath: String): String

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(Modifier.fillMaxSize()) { Screen() }
            }
        }
    }

    // PNGs are copied byte for byte; other formats become Display P3 PNGs first
    private fun toPng(uri: Uri, out: File) {
        if (contentResolver.getType(uri) == "image/png") {
            contentResolver.openInputStream(uri)!!.use { i -> out.outputStream().use { i.copyTo(it) } }
        } else {
            val bmp = ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver, uri)) { d, _, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                d.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.DISPLAY_P3))
            }
            out.outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
            bmp.recycle()
        }
    }

    private fun run(context: Context, uris: List<Uri>, projection: Int, crop: Boolean): String = try {
        val inputs = uris.mapIndexed { i, uri -> File(cacheDir, "in$i.png").also { toPng(uri, it) } }
        val name = "StitchP3_${System.currentTimeMillis()}.png"
        val out = File(cacheDir, name)
        val msg = nativeStitchPanorama(inputs.map { it.absolutePath }.toTypedArray(), projection, crop, out.absolutePath)
        if (msg.startsWith("STITCHED")) save(context, out, name)
        inputs.forEach { it.delete() }
        out.delete()
        msg
    } catch (t: Throwable) {
        "FAILED // ${t.message}"
    }

    private fun save(context: Context, file: File, name: String) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/StitchP3")
        }
        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)!!
        context.contentResolver.openOutputStream(uri)!!.use { o -> file.inputStream().use { it.copyTo(o) } }
    }

    @Composable
    private fun Screen() {
        val scope = rememberCoroutineScope()
        var uris by remember { mutableStateOf(emptyList<Uri>()) }
        var projection by remember { mutableIntStateOf(0) }
        var crop by remember { mutableStateOf(true) }
        var busy by remember { mutableStateOf(false) }
        var status by remember { mutableStateOf("Select 2 or more overlapping photos") }
        val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) {
            if (it.isNotEmpty()) { uris = it; status = "${it.size} photos selected" }
        }

        Column(Modifier.safeDrawingPadding().padding(16.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Text("StitchP3", style = MaterialTheme.typography.headlineMedium)
            Button({ picker.launch(arrayOf("image/*")) }, Modifier.fillMaxWidth(), enabled = !busy) {
                Text("Select photos")
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("Auto" to 0, "Flat" to 3, "Cylinder" to 2, "Sphere" to 1).forEach { (label, code) ->
                    FilterChip(selected = projection == code, onClick = { projection = code }, label = { Text(label) })
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Crop empty edges", Modifier.weight(1f))
                Switch(checked = crop, onCheckedChange = { crop = it })
            }
            Button(
                onClick = {
                    busy = true
                    status = "Stitching..."
                    scope.launch {
                        status = withContext(Dispatchers.Default) { run(applicationContext, uris, projection, crop) }
                        busy = false
                    }
                },
                modifier = Modifier.fillMaxWidth(),
                enabled = !busy && uris.size >= 2
            ) { Text("Stitch") }
            if (busy) LinearProgressIndicator(Modifier.fillMaxWidth())
            Text(status)
        }
    }
}
