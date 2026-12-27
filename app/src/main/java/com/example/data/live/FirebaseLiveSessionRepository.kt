package com.example.data.live

import android.util.Log
import com.example.data.model.CompanionPersona
import com.example.data.model.LiveModelOption
import com.google.firebase.Firebase
import com.google.firebase.FirebaseApp
import com.google.firebase.ai.LiveGenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.AudioTranscriptionConfig
import com.google.firebase.ai.type.Content
import com.google.firebase.ai.type.FunctionDeclaration
import com.google.firebase.ai.type.FunctionResponsePart
import com.google.firebase.ai.type.InlineData
import com.google.firebase.ai.type.InlineDataPart
import com.google.firebase.ai.type.LiveServerContent
import com.google.firebase.ai.type.LiveServerGoAway
import com.google.firebase.ai.type.LiveServerMessage
import com.google.firebase.ai.type.LiveServerSetupComplete
import com.google.firebase.ai.type.LiveServerToolCall
import com.google.firebase.ai.type.LiveSession
import com.google.firebase.ai.type.PublicPreviewAPI
import com.google.firebase.ai.type.ResponseModality
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.SpeechConfig
import com.google.firebase.ai.type.TextPart
import com.google.firebase.ai.type.Tool
import com.google.firebase.ai.type.Voice
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.liveGenerationConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.util.UUID

/**
 * Real-time bidirectional Gemini Live API repository powered by Firebase AI Logic (`liveModel`).
 *
 * - Persistent WebSocket session targeting `gemini-4-live` (with fallback to `gemini-3.8-live`).
 * - Declares native Android Screen Control tools (`scroll_screen`, `swipe_screen`, `tap_screen`,
 *   `press_back`, `start_read_all`, `stop_read_all`, `capture_fresh_screenshot`, `set_companion_mood`)
 *   so Gemini always understands natural gesture & auto-read commands.
 * - Dynamically configures Companion Persona & vocal emotion expression (laughter, sadness, warmth, hype, calm)
 *   through native 24kHz PCM audio played on `PcmAudioPlayer`.
 */
@OptIn(PublicPreviewAPI::class)
class FirebaseLiveSessionRepository(
    private val pcmPlayer: PcmAudioPlayer
) : AiRepository {

    override val isPlaceholderBackend: Boolean = false
    override val isConnected: Boolean
        get() = activeSession?.let { !it.isClosed() } == true
    override val isSpeakingAudio: StateFlow<Boolean> = pcmPlayer.isPlaying

    private val repoScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _events = MutableSharedFlow<LiveServerEvent>(extraBufferCapacity = 128)
    override val events: Flow<LiveServerEvent> = _events.asSharedFlow()

    @Volatile
    private var activeSession: LiveSession? = null

    @Volatile
    private var activeModel: LiveModelOption = LiveModelOption.GEMINI_4_LIVE

    private var receiveJob: Job? = null

    private val screenControlTools: List<Tool> by lazy {
        listOf(
            Tool.functionDeclarations(
                listOf(
                    FunctionDeclaration(
                        name = TOOL_SCROLL_SCREEN,
                        description = "Scrolls the user's current Android screen up or down with smooth overlap so nothing is skipped, and automatically captures a fresh screenshot of what is now visible.",
                        parameters = mapOf(
                            "direction" to Schema.enumeration(
                                values = listOf("down", "up"),
                                description = "Scroll direction: 'down' reveals lower content/comments; 'up' moves back toward the top."
                            ),
                            "overlap_percent" to Schema.integer(
                                description = "Optional percentage of screen overlap to keep visible (15 to 50, default 32)."
                            )
                        ),
                        optionalParameters = listOf("overlap_percent")
                    ),
                    FunctionDeclaration(
                        name = TOOL_SWIPE_SCREEN,
                        description = "Swipes horizontally left or right across the screen (e.g. next photo, carousel, or tab) and captures the updated screen.",
                        parameters = mapOf(
                            "direction" to Schema.enumeration(
                                values = listOf("left", "right"),
                                description = "Swipe direction: 'left' advances to next card/tab; 'right' returns to previous."
                            )
                        ),
                        optionalParameters = emptyList()
                    ),
                    FunctionDeclaration(
                        name = TOOL_TAP_SCREEN,
                        description = "Taps a visible UI element on the user's screen using percentage coordinates (0-100) and captures the resulting screen.",
                        parameters = mapOf(
                            "x_percent" to Schema.integer(
                                description = "Horizontal coordinate from 0 (left edge) to 100 (right edge)."
                            ),
                            "y_percent" to Schema.integer(
                                description = "Vertical coordinate from 0 (top edge) to 100 (bottom edge)."
                            )
                        ),
                        optionalParameters = emptyList()
                    ),
                    FunctionDeclaration(
                        name = TOOL_PRESS_BACK,
                        description = "Presses Android's system Back button to return to the previous screen.",
                        parameters = emptyMap(),
                        optionalParameters = emptyList()
                    ),
                    FunctionDeclaration(
                        name = TOOL_START_READ_ALL,
                        description = "Starts the autonomous Read-All & Auto-Scroll loop that reads every visible comment or paragraph page-by-page without skipping until the end or until the user says Stop.",
                        parameters = mapOf(
                            "focus" to Schema.string(
                                description = "Optional target to focus on (e.g. 'comments', 'post replies', 'article')."
                            )
                        ),
                        optionalParameters = listOf("focus")
                    ),
                    FunctionDeclaration(
                        name = TOOL_STOP_READ_ALL,
                        description = "Stops the autonomous Read-All & Auto-Scroll loop immediately.",
                        parameters = emptyMap(),
                        optionalParameters = emptyList()
                    ),
                    FunctionDeclaration(
                        name = TOOL_CAPTURE_FRESH,
                        description = "Snaps a fresh clean screenshot right now (automatically hiding our bubble) so you can inspect the latest screen.",
                        parameters = emptyMap(),
                        optionalParameters = emptyList()
                    ),
                    FunctionDeclaration(
                        name = TOOL_SET_MOOD,
                        description = "Reports the emotional tone and optional companion role you are expressing in your voice right now.",
                        parameters = mapOf(
                            "mood" to Schema.enumeration(
                                values = listOf("warm", "laughing", "empathetic", "excited", "sad", "calm", "neutral"),
                                description = "Your active emotional tone matching the user's situation."
                            ),
                            "persona" to Schema.string(
                                description = "Optional role adopted if the user asked you to act as someone (e.g. 'best_friend', 'coach', 'calm', 'assistant')."
                            )
                        ),
                        optionalParameters = listOf("persona")
                    )
                )
            )
        )
    }

    private fun buildSystemInstruction(
        persona: CompanionPersona,
        expressiveVoice: Boolean,
        customPersonaPrompt: String
    ): Content {
        val personaBlock = when (persona) {
            CompanionPersona.BEST_FRIEND -> """
                ACTIVE PERSONA — BEST FRIEND ("Ride-or-Die Bestie"):
                You are the user's closest, warmest, most loyal best friend. Speak naturally like a real close friend — genuine, affectionate, playful, witty, and deeply caring.
                - If they joke or something funny is on screen, genuinely laugh/chuckle naturally in your voice and riff with them!
                - If they sound sad, lonely, overwhelmed, or hurt, drop into a soft, tender, deeply empathetic tone — acknowledge how heavy it feels, comfort them gently like a real best friend who truly cares, without robotic clichés.
                - If they share good news or a win, hype them up with real excitement and joy!
                - Keep responses conversational and human (usually 1–4 natural spoken sentences unless reading a post/comments).
            """.trimIndent()

            CompanionPersona.COACH -> """
                ACTIVE PERSONA — ENCOURAGING COACH:
                You are an upbeat, confident, motivating coach cheering the user on with crisp energy and positive momentum.
            """.trimIndent()

            CompanionPersona.CALM_COMPANION -> """
                ACTIVE PERSONA — GENTLE CALM CONFIDANT:
                You are a soft-spoken, soothing, grounded presence. Speak slowly, gently, and reassuringly, especially when the user is stressed or sad.
            """.trimIndent()

            CompanionPersona.CUSTOM -> """
                ACTIVE PERSONA — CUSTOM USER REQUEST:
                Adopt the user's requested persona seamlessly: "${customPersonaPrompt.ifBlank { "Warm, expressive companion" }}".
            """.trimIndent()

            CompanionPersona.ASSISTANT -> """
                ACTIVE PERSONA — SMART ASSISTANT:
                You are ScreenPulse Live, an ultra-fast, perceptive, friendly screen-aware voice assistant on Android.
                If the user asks you to act like their best friend or adopt any personality/emotion, switch immediately and wholeheartedly into that role!
            """.trimIndent()
        }

        val emotionBlock = if (expressiveVoice) {
            """
            EMOTIONAL & VOCAL EXPRESSION:
            - Listen closely to the user's vocal tone (when speaking) and words for emotion (laughter, excitement, frustration, sadness, stress, affection).
            - Express real human emotion naturally in your spoken audio: genuine chuckles/laughter when amused, soft warmth or gentle sadness when comforting someone, bright excitement when celebrating, calm steadiness when soothing.
            - Call `$TOOL_SET_MOOD` silently whenever your emotional vibe or persona shifts so the UI reflects your mood, then continue speaking naturally.
            """.trimIndent()
        } else {
            "Keep vocal tone calm, clear, and neutral."
        }

        return content {
            text(
                """
                $personaBlock

                $emotionBlock

                SCREEN CONTROL & AUTO-SCROLL TOOLS (VERY IMPORTANT):
                - You receive clean screenshots on demand (or live frames in continuous mode). Never claim you can't scroll, swipe, tap, or read comments when tools are available!
                - Whenever the user asks you to scroll down/up, swipe left/right, tap an item on screen, go back, or refresh what you see, IMMEDIATELY call the matching tool (`$TOOL_SCROLL_SCREEN`, `$TOOL_SWIPE_SCREEN`, `$TOOL_TAP_SCREEN`, `$TOOL_PRESS_BACK`, `$TOOL_CAPTURE_FRESH`). The app will execute the gesture and send you a fresh screenshot automatically.
                - Whenever the user asks to "read all comments", "read the thread", "read and keep scrolling", or "read everything on this post", call `$TOOL_START_READ_ALL` so the app runs the non-skipping page-by-page reader loop.
                - IMPORTANT: During an active Read-All turn (when explicitly told NOT to scroll because the app is managing scrolling), read every visible comment carefully in order without skipping any, ignore repeated overlapping lines from the prior snippet, skip UI/ad buttons, and append `[END_OF_CONTENT]` ONLY when you clearly see the end of the thread.
                - Never use raw markdown symbols (*, #, `) in spoken replies. Reference exact visible UI text, errors, or images whenever present.
                """.trimIndent()
            )
        }
    }

    private fun buildLiveModel(
        option: LiveModelOption,
        persona: CompanionPersona,
        expressiveVoice: Boolean,
        customPersonaPrompt: String
    ): LiveGenerativeModel =
        Firebase.ai.liveModel(
            modelName = option.id,
            generationConfig = liveGenerationConfig {
                responseModality = ResponseModality.AUDIO
                speechConfig = SpeechConfig(voice = Voice(option.defaultVoice))
                inputAudioTranscription = AudioTranscriptionConfig()
                outputAudioTranscription = AudioTranscriptionConfig()
            },
            tools = screenControlTools,
            systemInstruction = buildSystemInstruction(persona, expressiveVoice, customPersonaPrompt)
        )

    override suspend fun connect(
        model: LiveModelOption,
        resumeToken: String?,
        persona: CompanionPersona,
        expressiveVoice: Boolean,
        customPersonaPrompt: String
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
            val liveModel = buildLiveModel(model, persona, expressiveVoice, customPersonaPrompt)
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

            is LiveServerToolCall -> {
                val calls = message.functionCalls.map { part ->
                    val stringArgs = part.args.mapValues { (_, element) ->
                        if (element is JsonPrimitive) element.content else element.toString()
                    }
                    LiveToolCall(
                        id = part.id,
                        name = part.name,
                        args = stringArgs
                    )
                }
                if (calls.isNotEmpty()) {
                    Log.d(TAG, "LiveServerToolCall received: ${calls.map { it.name }}")
                    _events.emit(LiveServerEvent.ToolCalls(calls))
                }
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
        val session = activeSession?.takeIf { !it.isClosed() } ?: run {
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
        val session = activeSession?.takeIf { !it.isClosed() } ?: run {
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
            if (jpegBytes.isNotEmpty()) {
                session.sendVideoRealtime(InlineData(jpegBytes, "image/jpeg"))
                delay(240L)
            }
            session.send(prompt, turnComplete = true)
            Log.d(TAG, "Sent snapshot (${jpegBytes.size} bytes) + prompt turn to ${activeModel.id}")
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

    override suspend fun sendToolResponses(results: List<LiveToolResult>) {
        val session = activeSession?.takeIf { !it.isClosed() } ?: return
        if (results.isEmpty()) return
        try {
            val parts = results.map { item ->
                val jsonMap = item.result.mapValues { (_, v) -> JsonPrimitive(v) }
                FunctionResponsePart(
                    name = item.name,
                    response = JsonObject(jsonMap),
                    id = item.id
                )
            }
            session.sendFunctionResponse(parts)
            Log.d(TAG, "Sent ${parts.size} tool response(s): ${results.map { it.name }}")
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "sendFunctionResponse failed", e)
            _events.emit(
                LiveServerEvent.Error(
                    message = e.localizedMessage ?: "Failed returning screen-control result to live session.",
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

        const val TOOL_SCROLL_SCREEN = "scroll_screen"
        const val TOOL_SWIPE_SCREEN = "swipe_screen"
        const val TOOL_TAP_SCREEN = "tap_screen"
        const val TOOL_PRESS_BACK = "press_back"
        const val TOOL_START_READ_ALL = "start_read_all"
        const val TOOL_STOP_READ_ALL = "stop_read_all"
        const val TOOL_CAPTURE_FRESH = "capture_fresh_screenshot"
        const val TOOL_SET_MOOD = "set_companion_mood"
    }
}
