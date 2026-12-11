package com.stitchp3.pano

import android.content.ContentValues
import android.content.Context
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

    external fun nativeStitchPanorama(paths: Array<String>, outPath: String): String

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface(Modifier.fillMaxSize()) { Screen() }
            }
        }
    }

    private fun toPng(uri: Uri, file: File): Boolean {
        require(contentResolver.getType(uri) == "image/png") { "Select PNG files only" }
        contentResolver.openInputStream(uri)!!.use { i -> file.outputStream().use { i.copyTo(it) } }
        return file.exists() && file.length() > 0
    }

    private fun run(context: Context, uris: List<Uri>): String {
        val inputs = mutableListOf<File>()
        val name = "StitchP3_${System.currentTimeMillis()}.png"
        val out = File(cacheDir, name)
        return try {
            uris.forEachIndexed { i, uri ->
                val f = File(cacheDir, "in$i.png")
                if (toPng(uri, f)) inputs.add(f)
            }
            if (inputs.size < 2) {
                return "FAILED // COULD NOT PREPARE AT LEAST 2 PNG IMAGES"
            }
            val msg = nativeStitchPanorama(
                inputs.map { it.absolutePath }.toTypedArray(),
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
        var busy by remember { mutableStateOf(false) }
        var status by remember { mutableStateOf("Select 2 or more 16-bit Display P3 PNGs") }
        val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) {
            if (it.isNotEmpty()) { uris = it; status = "${it.size} PNGs selected" }
        }

        Column(Modifier.safeDrawingPadding().padding(16.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Text("StitchP3", style = MaterialTheme.typography.headlineMedium)
            Button({ picker.launch(arrayOf("image/png")) }, Modifier.fillMaxWidth(), enabled = !busy) {
                Text("Select PNGs")
            }
            Button(
                onClick = {
                    busy = true
                    status = "Stitching..."
                    scope.launch {
                        status = withContext(Dispatchers.Default) { run(applicationContext, uris) }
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
