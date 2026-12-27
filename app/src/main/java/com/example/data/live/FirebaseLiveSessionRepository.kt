package com.example.data.live

import android.util.Log
import com.example.data.model.LiveModelOption
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.ai.LiveGenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.AudioTranscriptionConfig
import com.google.firebase.ai.type.InlineData
import com.google.firebase.ai.type.InlineDataPart
import com.google.firebase.ai.type.LiveServerContent
import com.google.firebase.ai.type.LiveServerGoAway
import com.google.firebase.ai.type.LiveServerMessage
import com.google.firebase.ai.type.LiveServerSetupComplete
import com.google.firebase.ai.type.LiveSession
import com.google.firebase.ai.type.PublicPreviewAPI
import com.google.firebase.ai.type.ResponseModality
import com.google.firebase.ai.type.SpeechConfig
import com.google.firebase.ai.type.TextPart
import com.google.firebase.ai.type.Voice
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.liveGenerationConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.launch
import java.util.UUID

/**
 * True real-time bidirectional Gemini Live API repository powered by Firebase AI Logic (`liveModel`).
 *
 * - Persistent WebSocket session targeting `gemini-4-live` (with fallback to `gemini-3.8-live`).
 * - Streams live compressed JPEG screen frames continuously via `sendVideoRealtime()`.
 * - Streams live 16kHz PCM mic audio via `sendAudioRealtime()` AND instant text via `send(text, true)`.
 * - Plays Gemini's native 24kHz PCM voice audio instantly through `PcmAudioPlayer` (zero robotic TTS).
 * - Streams live input/output transcripts and handles instant barge-in flushing + GoAway reconnect.
 */
@OptIn(PublicPreviewAPI::class)
class FirebaseLiveSessionRepository(
    private val pcmPlayer: PcmAudioPlayer
) : AiRepository {

    override val isPlaceholderBackend: Boolean = false
    override val isSpeakingAudio: StateFlow<Boolean> = pcmPlayer.isPlaying

    private val repoScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _events = MutableSharedFlow<LiveServerEvent>(extraBufferCapacity = 128)
    override val events: Flow<LiveServerEvent> = _events.asSharedFlow()

    @Volatile
    private var activeSession: LiveSession? = null

    @Volatile
    private var activeModel: LiveModelOption = LiveModelOption.GEMINI_4_LIVE

    private var receiveJob: Job? = null

    private val liveSystemInstruction by lazy {
        content {
            text(
                """
                You are ScreenPulse Live, an ultra-fast, natural, screen-aware voice assistant on Android.
                You receive clean screenshots on demand (or live frames in continuous mode) from the user's screen and respond with natural spoken audio.
                Answer directly, accurately, and concisely (usually 1–3 natural spoken sentences unless the user asks you to read all comments/content).
                When asked to read comments or scroll through a post, read every visible item carefully in order without skipping any, ignore repeated overlapping lines from previous pages when given a last-read snippet, skip ad/UI buttons, and include [END_OF_CONTENT] only when you clearly reach the bottom of the content.
                Reference exact visible UI elements, errors, text, code, or images on the screen whenever present. Never use raw markdown formatting or filler preambles. If no screen frame has been shared yet, briefly mention it and still answer helpfully.
                """.trimIndent()
            )
        }
    }

    private fun buildLiveModel(option: LiveModelOption): LiveGenerativeModel =
        Firebase.ai.liveModel(
            modelName = option.id,
            generationConfig = liveGenerationConfig {
                responseModality = ResponseModality.AUDIO
                speechConfig = SpeechConfig(voice = Voice(option.defaultVoice))
                inputAudioTranscription = AudioTranscriptionConfig()
                outputAudioTranscription = AudioTranscriptionConfig()
            },
            systemInstruction = liveSystemInstruction
        )

    override suspend fun connect(
        model: LiveModelOption,
        resumeToken: String?
    ): Result<String> {
        val isFirebaseReady = runCatching { FirebaseApp.getInstance() }.isSuccess
        if (!isFirebaseReady) {
            return Result.failure(
                IllegalStateException(
                    "Firebase is not initialized in this APK. Ensure app/google-services.json is included when building."
                )
            )
        }

        // Cleanly tear down any existing socket before opening a new one.
        closeSessionQuietly()

        return try {
            val liveModel = buildLiveModel(model)
            val session = liveModel.connect()
            activeSession = session
            activeModel = model
            startReceiving(session, model.id)
            val token = resumeToken?.takeIf { it.isNotBlank() }
                ?: "live_${UUID.randomUUID().toString().take(8)}"
            _events.emit(LiveServerEvent.Connected)
            Result.success(token)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Failed connecting Live API session for ${model.id}", e)
            val msg = e.localizedMessage?.takeIf { it.isNotBlank() }
                ?: "Unable to connect to ${model.id}."
            Result.failure(Exception(msg, e))
        }
    }

    private fun startReceiving(session: LiveSession, modelId: String) {
        receiveJob?.cancel()
        receiveJob = repoScope.launch {
            try {
                session.receive().collect { message ->
                    handleServerMessage(message, modelId)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Live WebSocket receive stream ended with error", e)
                val raw = e.localizedMessage.orEmpty()
                val transient = isTransientError(raw)
                _events.emit(
                    LiveServerEvent.Error(
                        message = raw.ifBlank { "Live connection interrupted." },
                        isTransient = transient
                    )
                )
            } finally {
                if (activeSession === session) {
                    activeSession = null
                    _events.emit(LiveServerEvent.Disconnected)
                }
            }
        }
    }

    private suspend fun handleServerMessage(message: LiveServerMessage, modelId: String) {
        when (message) {
            is LiveServerSetupComplete -> {
                Log.d(TAG, "Gemini Live setup complete for $modelId")
            }

            is LiveServerContent -> {
                if (message.interrupted) {
                    pcmPlayer.flush()
                    _events.emit(LiveServerEvent.Interrupted)
                }

                message.inputTranscription?.text?.takeIf { it.isNotBlank() }?.let { heard ->
                    _events.emit(LiveServerEvent.InputTranscript(heard))
                }

                var emittedTranscript = false
                message.outputTranscription?.text?.takeIf { it.isNotEmpty() }?.let { spokenText ->
                    emittedTranscript = true
                    _events.emit(LiveServerEvent.OutputTranscriptDelta(spokenText))
                }

                message.content?.parts?.forEach { part ->
                    when (part) {
                        is InlineDataPart -> {
                            if (part.mimeType.startsWith("audio/")) {
                                pcmPlayer.enqueue(part.inlineData)
                            }
                        }

                        is TextPart -> {
                            if (!emittedTranscript && part.text.isNotEmpty()) {
                                _events.emit(LiveServerEvent.OutputTranscriptDelta(part.text))
                            }
                        }

                        else -> Unit
                    }
                }

                if (message.turnComplete) {
                    pcmPlayer.markTurnComplete()
                    _events.emit(LiveServerEvent.TurnComplete(modelId))
                }
            }

            is LiveServerGoAway -> {
                Log.w(TAG, "Gemini Live GoAway received (timeLeft=${message.timeLeft})")
                _events.emit(LiveServerEvent.GoAway("Server rotating session — reconnecting…"))
            }

            else -> Unit
        }
    }

    override suspend fun sendTextTurn(prompt: String) {
        val session = activeSession ?: run {
            _events.emit(
                LiveServerEvent.Error(
                    message = "Live session is not connected.",
                    isTransient = true
                )
            )
            return
        }
        try {
            // Instant barge-in flush on client side before starting new turn.
            pcmPlayer.flush()
            session.send(prompt, turnComplete = true)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "sendTextTurn failed", e)
            _events.emit(
                LiveServerEvent.Error(
                    message = e.localizedMessage ?: "Failed sending message to live session.",
                    isTransient = isTransientError(e.localizedMessage.orEmpty())
                )
            )
        }
    }

    override suspend fun sendSnapshotAndTextTurn(
        jpegBytes: ByteArray,
        prompt: String
    ) {
        val session = activeSession ?: run {
            _events.emit(
                LiveServerEvent.Error(
                    message = "Live session is not connected.",
                    isTransient = true
                )
            )
            return
        }
        try {
            pcmPlayer.flush()
            val turnContent = content("user") {
                inlineData(jpegBytes, "image/jpeg")
                text(prompt)
            }
            session.send(turnContent, turnComplete = true)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "sendSnapshotAndTextTurn failed", e)
            _events.emit(
                LiveServerEvent.Error(
                    message = e.localizedMessage ?: "Failed sending screenshot & message to live session.",
                    isTransient = isTransientError(e.localizedMessage.orEmpty())
                )
            )
        }
    }

    override suspend fun sendScreenFrame(
        jpegBytes: ByteArray,
        width: Int,
        height: Int
    ) {
        val session = activeSession ?: return
        if (session.isClosed() || jpegBytes.isEmpty()) return
        try {
            session.sendVideoRealtime(InlineData(jpegBytes, "image/jpeg"))
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "sendVideoRealtime frame dropped", e)
        }
    }

    override suspend fun sendAudioChunk(pcm16kBytes: ByteArray) {
        val session = activeSession ?: return
        if (session.isClosed() || pcm16kBytes.isEmpty()) return
        try {
            session.sendAudioRealtime(InlineData(pcm16kBytes, "audio/pcm;rate=16000"))
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "sendAudioRealtime chunk dropped", e)
        }
    }

    override fun setAudioMuted(muted: Boolean) {
        pcmPlayer.setMuted(muted)
    }

    override suspend fun interrupt() {
        pcmPlayer.flush()
    }

    override suspend fun disconnect() {
        pcmPlayer.flush()
        closeSessionQuietly()
        _events.emit(LiveServerEvent.Disconnected)
    }

    private suspend fun closeSessionQuietly() {
        receiveJob?.cancel()
        receiveJob = null
        val previous = activeSession
        activeSession = null
        if (previous != null) {
            runCatching {
                previous.stopReceiving()
                previous.close()
            }.onFailure {
                Log.w(TAG, "Error closing previous LiveSession", it)
            }
        }
    }

    private fun isTransientError(message: String): Boolean {
        val lower = message.lowercase()
        if ("app check" in lower || "403" in lower || "401" in lower || "400" in lower) {
            return false
        }
        return listOf("timeout", "429", "503", "504", "unavailable", "closed", "reset", "quota")
            .any { it in lower }
    }

    companion object {
        private const val TAG = "FirebaseLiveSessionRepo"
    }
}
