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
import kotlin.math.max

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

    private fun toPng(uri: Uri, out: File, maxDim: Int = 2560): Boolean {
        val mime = contentResolver.getType(uri)
        if (mime == "image/png") {
            val len = contentResolver.openInputStream(uri)?.use { it.available() } ?: -1
            if (len in 1..(12 * 1024 * 1024)) {
                contentResolver.openInputStream(uri)?.use { i ->
                    out.outputStream().use { o -> i.copyTo(o) }
                }
                if (out.exists() && out.length() > 0) return true
            }
        }

        val source = ImageDecoder.createSource(contentResolver, uri)
        val bmp = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.DISPLAY_P3))
            val longest = max(info.size.width, info.size.height)
            if (longest > maxDim && maxDim > 0) {
                val scale = maxDim.toFloat() / longest.toFloat()
                decoder.setTargetSize(
                    max(1, (info.size.width * scale).toInt()),
                    max(1, (info.size.height * scale).toInt())
                )
            }
        }
        return try {
            out.outputStream().use { o -> bmp.compress(Bitmap.CompressFormat.PNG, 100, o) }
            out.exists() && out.length() > 0
        } finally {
            bmp.recycle()
        }
    }

    private fun run(context: Context, uris: List<Uri>, projection: Int, crop: Boolean): String {
        val inputs = mutableListOf<File>()
        val name = "StitchP3_${System.currentTimeMillis()}.png"
        val out = File(cacheDir, name)
        return try {
            uris.forEachIndexed { i, uri ->
                val f = File(cacheDir, "in$i.png")
                if (toPng(uri, f)) inputs.add(f)
            }
            if (inputs.size < 2) {
                return "FAILED // COULD NOT PREPARE AT LEAST 2 IMAGES"
            }
            val msg = nativeStitchPanorama(
                inputs.map { it.absolutePath }.toTypedArray(),
                projection,
                crop,
                out.absolutePath
            )
            if (msg.startsWith("STITCHED") && out.exists() && out.length() > 0) {
                save(context, out, name)
            }
            msg
        } catch (t: Throwable) {
            "FAILED // ${t.javaClass.simpleName}: ${t.message}"
        } finally {
            inputs.forEach { it.delete() }
            out.delete()
        }
    }

    private fun save(context: Context, file: File, name: String) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/StitchP3")
        }
        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("MediaStore insert returned null")
        val outStream = context.contentResolver.openOutputStream(uri)
            ?: throw IllegalStateException("MediaStore openOutputStream returned null")
        outStream.use { o -> file.inputStream().use { i -> i.copyTo(o) } }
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
