package com.example.data.live

import com.example.data.local.PreferencesManager
import com.example.data.local.SessionRepository
import com.example.data.model.AppSettings
import com.example.data.model.CaptureMode
import com.example.data.model.CaptureStatus
import com.example.data.model.ChatMessage
import com.example.data.model.CompanionPersona
import com.example.data.model.EmotionMood
import com.example.data.model.FrameTelemetry
import com.example.data.model.LiveModelOption
import com.example.data.model.LiveSessionSnapshot
import com.example.data.model.MessageRole
import com.example.data.model.SessionConnectionState
import com.example.service.CapturedFrame
import com.example.service.ScreenControlBridge
import com.example.service.ScreenPulseAccessibilityService
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Stateful orchestrator for the real-time Gemini Live WebSocket session:
 * - Bridges FirebaseLiveSessionRepository (`gemini-4-live` / `gemini-3.8-live` native audio)
 * - Executes Gemini Live Tool Calls (`scroll_screen`, `swipe_screen`, `tap_screen`, `press_back`,
 *   `start_read_all`, `stop_read_all`, `capture_fresh_screenshot`, `set_companion_mood`)
 * - Manages Companion Persona & Emotional expression (Best Friend, Coach, Calm, Custom)
 * - Streams battery-smart on-demand screenshots or continuous MediaProjection frames
 * - Persists transcripts cleanly to offline Room storage
 */
class LiveSessionManager(
    private val aiRepository: AiRepository,
    private val voiceEngine: VoiceOutputEngine,
    private val micStreamer: LiveMicStreamer,
    private val sessionRepository: SessionRepository,
    private val preferencesManager: PreferencesManager
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private val _snapshot = MutableStateFlow(
        LiveSessionSnapshot(isPlaceholderBackend = aiRepository.isPlaceholderBackend)
    )
    val snapshot: StateFlow<LiveSessionSnapshot> = _snapshot.asStateFlow()

    private val _settings = MutableStateFlow(AppSettings())
    val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    private var messageObserverJob: Job? = null
    private var reconnectJob: Job? = null
    private var autoReadJob: Job? = null
    private var pendingTurnComplete: CompletableDeferred<String>? = null
    private val recentFrameTimestamps = ArrayDeque<Long>()

    private val assistantDraftBuffer = StringBuilder()
    private val userTranscriptBuffer = StringBuilder()

    init {
        scope.launch {
            preferencesManager.settingsFlow.collect { updated ->
                _settings.value = updated
                voiceEngine.setSpeechRate(updated.speechRate)
                val muteOutput = !updated.voiceOutputEnabled || updated.isMuted
                aiRepository.setAudioMuted(muteOutput)
                if (muteOutput) {
                    voiceEngine.stop()
                }
                _snapshot.update { current ->
                    val captureStatus = when {
                        current.frameTelemetry.captureStatus == CaptureStatus.OFF -> CaptureStatus.OFF
                        updated.privacyShieldActive -> CaptureStatus.PRIVACY_SHIELD
                        current.frameTelemetry.captureStatus == CaptureStatus.PAUSED -> CaptureStatus.PAUSED
                        else -> CaptureStatus.CAPTURING
                    }
                    current.copy(
                        activeModel = if (current.isUsingFallback) updated.fallbackModel else updated.primaryModel,
                        activePersona = updated.companionPersona,
                        frameTelemetry = current.frameTelemetry.copy(captureStatus = captureStatus)
                    )
                }
            }
        }

        scope.launch {
            aiRepository.isSpeakingAudio.collect { speaking ->
                _snapshot.update { it.copy(isSpeaking = speaking) }
            }
        }

        scope.launch {
            aiRepository.events.collect { event ->
                handleLiveEvent(event)
            }
        }

        scope.launch {
            ScreenControlBridge.accessibilityConnected.collect { connected ->
                _snapshot.update { it.copy(accessibilityConnected = connected) }
            }
        }
    }

    private suspend fun handleLiveEvent(event: LiveServerEvent) {
        when (event) {
            is LiveServerEvent.Connected -> {
                _snapshot.update {
                    it.copy(
                        connectionState = SessionConnectionState.CONNECTED,
                        statusNotice = null
                    )
                }
            }

            is LiveServerEvent.InputTranscript -> {
                userTranscriptBuffer.append(event.text)
                val currentHeard = userTranscriptBuffer.toString().trim()
                if (isStopCommand(currentHeard)) {
                    stopAutoRead(announce = false)
                    interruptCurrentTurn(recordInterruption = true)
                    flushUserTranscript()
                    return
                }
                if (currentHeard.endsWith(".") || currentHeard.endsWith("?") || currentHeard.endsWith("!")) {
                    val lower = currentHeard.lowercase()
                    flushUserTranscript()
                    inferMoodFromUserText(lower)
                    detectAndApplyPersonaSwitch(currentHeard)
                    if (isReadAllCommand(lower)) {
                        startAutoRead()
                    } else {
                        handleDirectGestureCommand(lower, silentIfNone = true)
                    }
                }
            }

            is LiveServerEvent.ToolCalls -> {
                handleModelToolCalls(event.calls)
            }

            is LiveServerEvent.OutputTranscriptDelta -> {
                flushUserTranscript()
                assistantDraftBuffer.append(event.delta)
                val draft = assistantDraftBuffer.toString()
                inferMoodFromAssistantText(draft)
                _snapshot.update {
                    it.copy(
                        isGenerating = true,
                        streamingDraft = draft,
                        lastAssistantReply = draft
                    )
                }
            }

            is LiveServerEvent.TurnComplete -> {
                flushUserTranscript()
                val finalReply = assistantDraftBuffer.toString().trim()
                assistantDraftBuffer.clear()
                val displayReply = finalReply.replace(END_MARKER, "").trim()
                val sessionId = _snapshot.value.activeSessionId
                if (displayReply.isNotBlank() && sessionId != null) {
                    sessionRepository.appendMessage(
                        ChatMessage(
                            sessionId = sessionId,
                            role = MessageRole.ASSISTANT,
                            content = displayReply,
                            modelId = event.modelId,
                            isPlaceholder = false,
                            frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
                        )
                    )
                }
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        streamingDraft = "",
                        lastAssistantReply = displayReply.ifBlank { it.lastAssistantReply }
                    )
                }
                pendingTurnComplete?.complete(finalReply)
            }

            is LiveServerEvent.Interrupted -> {
                savePartialAssistantAsInterrupted()
                pendingTurnComplete?.cancel()
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        isSpeaking = false,
                        streamingDraft = "",
                        statusNotice = "Interrupted (barge-in)."
                    )
                }
            }

            is LiveServerEvent.GoAway -> {
                _snapshot.update { it.copy(statusNotice = event.reason) }
                reconnectWithResumption(useFallbackModel = _snapshot.value.isUsingFallback)
            }

            is LiveServerEvent.Error -> {
                val hadNoDraft = assistantDraftBuffer.isEmpty()
                val wasGenerating = _snapshot.value.isGenerating
                savePartialAssistantAsInterrupted()
                pendingTurnComplete?.cancel()
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        streamingDraft = "",
                        connectionState = if (event.isTransient) {
                            SessionConnectionState.RECONNECTING
                        } else {
                            SessionConnectionState.ERROR
                        },
                        lastAssistantReply = if (wasGenerating && hadNoDraft) {
                            "Live error: ${event.message}"
                        } else {
                            it.lastAssistantReply
                        },
                        statusNotice = event.message
                    )
                }
            }

            is LiveServerEvent.Disconnected -> {
                stopMic()
                if (_snapshot.value.connectionState == SessionConnectionState.CONNECTED) {
                    _snapshot.update {
                        it.copy(
                            connectionState = SessionConnectionState.DISCONNECTED,
                            isGenerating = false
                        )
                    }
                }
            }
        }
    }

    private suspend fun handleModelToolCalls(calls: List<LiveToolCall>) {
        val prefs = _settings.value
        val sessionId = _snapshot.value.activeSessionId
        val responses = mutableListOf<LiveToolResult>()

        for (call in calls) {
            when (call.name) {
                FirebaseLiveSessionRepository.TOOL_SET_MOOD -> {
                    val mood = EmotionMood.fromTag(call.args["mood"])
                    voiceEngine.setMood(mood)
                    val rawPersona = call.args["persona"]?.trim()?.lowercase().orEmpty()
                    val matchedPersona = when {
                        "best" in rawPersona || "friend" in rawPersona -> CompanionPersona.BEST_FRIEND
                        "coach" in rawPersona -> CompanionPersona.COACH
                        "calm" in rawPersona -> CompanionPersona.CALM_COMPANION
                        "assistant" in rawPersona -> CompanionPersona.ASSISTANT
                        else -> null
                    }
                    if (matchedPersona != null && matchedPersona != _settings.value.companionPersona) {
                        preferencesManager.setCompanionPersona(matchedPersona)
                    }
                    _snapshot.update {
                        it.copy(
                            currentMood = mood,
                            activePersona = matchedPersona ?: it.activePersona
                        )
                    }
                    responses += LiveToolResult(
                        id = call.id,
                        name = call.name,
                        result = mapOf("status" to "ok", "mood" to mood.label)
                    )
                }

                FirebaseLiveSessionRepository.TOOL_START_READ_ALL -> {
                    val service = ScreenPulseAccessibilityService.instance
                    if (service == null) {
                        _snapshot.update {
                            it.copy(statusNotice = "Enable Screen Control (Accessibility) to auto-read & scroll.")
                        }
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf(
                                "status" to "accessibility_disabled",
                                "instruction" to "Tell the user kindly to tap 'Enable Control' so you can scroll and read comments."
                            )
                        )
                    } else if (_snapshot.value.isAutoReading) {
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf("status" to "already_reading")
                        )
                    } else {
                        startAutoRead()
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf(
                                "status" to "started_read_all_loop",
                                "instruction" to "Give a quick 2-4 word confirmation (e.g. 'Starting now'); the Read-All loop will send page 1 immediately."
                            )
                        )
                    }
                }

                FirebaseLiveSessionRepository.TOOL_STOP_READ_ALL -> {
                    stopAutoRead(announce = true)
                    responses += LiveToolResult(
                        id = call.id,
                        name = call.name,
                        result = mapOf("status" to "stopped")
                    )
                }

                FirebaseLiveSessionRepository.TOOL_SCROLL_SCREEN -> {
                    val service = ScreenPulseAccessibilityService.instance
                    if (service == null) {
                        _snapshot.update {
                            it.copy(statusNotice = "Enable Screen Control (Accessibility) to scroll.")
                        }
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf(
                                "status" to "accessibility_disabled",
                                "instruction" to "Ask the user to tap 'Enable Control' in Accessibility Settings first."
                            )
                        )
                    } else if (_snapshot.value.isAutoReading) {
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf(
                                "status" to "managed_by_read_all",
                                "instruction" to "Do not manually scroll during an active Read-All page; the app scrolls automatically after your spoken turn."
                            )
                        )
                    } else {
                        val dir = call.args["direction"]?.lowercase() ?: "down"
                        val overlap = call.args["overlap_percent"]?.toIntOrNull()?.coerceIn(15, 50)
                            ?: prefs.scrollOverlapPercent
                        _snapshot.update { it.copy(statusNotice = "Scrolling $dir…") }
                        val ok = if (dir == "up") service.scrollUp(overlap) else service.scrollDown(overlap)
                        if (!ok) {
                            responses += LiveToolResult(
                                id = call.id,
                                name = call.name,
                                result = mapOf("status" to "gesture_failed")
                            )
                        } else {
                            delay(720L)
                            val captured = snapAndPushFrame(prefs, sessionId)
                            responses += LiveToolResult(
                                id = call.id,
                                name = call.name,
                                result = mapOf(
                                    "status" to if (captured) "scrolled_and_captured" else "scrolled",
                                    "direction" to dir,
                                    "overlap_percent" to overlap.toString()
                                )
                            )
                        }
                    }
                }

                FirebaseLiveSessionRepository.TOOL_SWIPE_SCREEN -> {
                    val service = ScreenPulseAccessibilityService.instance
                    if (service == null) {
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf("status" to "accessibility_disabled")
                        )
                    } else {
                        val dir = call.args["direction"]?.lowercase() ?: "left"
                        _snapshot.update { it.copy(statusNotice = "Swiping $dir…") }
                        val ok = if (dir == "right") service.swipeRight() else service.swipeLeft()
                        if (ok) {
                            delay(550L)
                            val captured = snapAndPushFrame(prefs, sessionId)
                            responses += LiveToolResult(
                                id = call.id,
                                name = call.name,
                                result = mapOf("status" to if (captured) "swiped_and_captured" else "swiped", "direction" to dir)
                            )
                        } else {
                            responses += LiveToolResult(id = call.id, name = call.name, result = mapOf("status" to "gesture_failed"))
                        }
                    }
                }

                FirebaseLiveSessionRepository.TOOL_TAP_SCREEN -> {
                    val service = ScreenPulseAccessibilityService.instance
                    if (service == null) {
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf("status" to "accessibility_disabled")
                        )
                    } else {
                        val xPct = (call.args["x_percent"]?.toFloatOrNull() ?: 50f).coerceIn(2f, 98f)
                        val yPct = (call.args["y_percent"]?.toFloatOrNull() ?: 50f).coerceIn(2f, 98f)
                        _snapshot.update { it.copy(statusNotice = "Tapping (${xPct.toInt()}%, ${yPct.toInt()}%)…") }
                        val ok = service.tapNormalized(xPct / 100f, yPct / 100f)
                        if (ok) {
                            delay(650L)
                            val captured = snapAndPushFrame(prefs, sessionId)
                            responses += LiveToolResult(
                                id = call.id,
                                name = call.name,
                                result = mapOf("status" to if (captured) "tapped_and_captured" else "tapped")
                            )
                        } else {
                            responses += LiveToolResult(id = call.id, name = call.name, result = mapOf("status" to "gesture_failed"))
                        }
                    }
                }

                FirebaseLiveSessionRepository.TOOL_PRESS_BACK -> {
                    val service = ScreenPulseAccessibilityService.instance
                    if (service == null) {
                        responses += LiveToolResult(
                            id = call.id,
                            name = call.name,
                            result = mapOf("status" to "accessibility_disabled")
                        )
                    } else {
                        _snapshot.update { it.copy(statusNotice = "Pressing Back…") }
                        val ok = service.performBack()
                        if (ok) {
                            delay(600L)
                            val captured = snapAndPushFrame(prefs, sessionId)
                            responses += LiveToolResult(
                                id = call.id,
                                name = call.name,
                                result = mapOf("status" to if (captured) "went_back_and_captured" else "went_back")
                            )
                        } else {
                            responses += LiveToolResult(id = call.id, name = call.name, result = mapOf("status" to "gesture_failed"))
                        }
                    }
                }

                FirebaseLiveSessionRepository.TOOL_CAPTURE_FRESH -> {
                    val captured = snapAndPushFrame(prefs, sessionId)
                    responses += LiveToolResult(
                        id = call.id,
                        name = call.name,
                        result = mapOf("status" to if (captured) "captured" else "capture_unavailable")
                    )
                }
            }
        }

        if (responses.isNotEmpty()) {
            aiRepository.sendToolResponses(responses)
        }
    }

    private suspend fun snapAndPushFrame(prefs: AppSettings, sessionId: Long?): Boolean {
        if (prefs.privacyShieldActive) return false
        return when (val outcome = captureBestSingleFrame(prefs)) {
            is CaptureOutcome.Success -> {
                if (sessionId != null) {
                    recordFrameTelemetryOnly(outcome.frame, sessionId)
                }
                aiRepository.sendScreenFrame(outcome.frame.jpegBytes, outcome.frame.width, outcome.frame.height)
                delay(200L)
                true
            }
            else -> false
        }
    }

    private suspend fun flushUserTranscript() {
        val spoken = userTranscriptBuffer.toString().trim()
        userTranscriptBuffer.clear()
        val sessionId = _snapshot.value.activeSessionId ?: return
        if (spoken.isBlank()) return
        val isFirst = _snapshot.value.messages.none { it.role == MessageRole.USER }
        sessionRepository.appendMessage(
            ChatMessage(
                sessionId = sessionId,
                role = MessageRole.USER,
                content = spoken,
                modelId = _snapshot.value.activeModel.id,
                frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
            )
        )
        if (isFirst) {
            sessionRepository.updateTitle(sessionId, spoken)
        }
    }

    private suspend fun savePartialAssistantAsInterrupted() {
        val partial = assistantDraftBuffer.toString().trim()
        assistantDraftBuffer.clear()
        val sessionId = _snapshot.value.activeSessionId
        if (partial.isNotBlank() && sessionId != null) {
            sessionRepository.appendMessage(
                ChatMessage(
                    sessionId = sessionId,
                    role = MessageRole.ASSISTANT,
                    content = "$partial [Interrupted]",
                    modelId = _snapshot.value.activeModel.id,
                    isPlaceholder = false,
                    wasInterrupted = true,
                    frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
                )
            )
        }
    }

    suspend fun ensureConnected(useFallback: Boolean = false): Long {
        val current = _snapshot.value
        val existingId = current.activeSessionId
        if (existingId != null &&
            current.connectionState == SessionConnectionState.CONNECTED &&
            aiRepository.isConnected &&
            !useFallback
        ) {
            return existingId
        }

        val prefs = preferencesManager.settingsFlow.first()
        val targetModel = if (useFallback) prefs.fallbackModel else prefs.primaryModel
        val tokenToResume = current.resumeToken.ifBlank { null }

        _snapshot.update {
            it.copy(
                connectionState = if (tokenToResume != null) {
                    SessionConnectionState.RECONNECTING
                } else {
                    SessionConnectionState.CONNECTING
                },
                activeModel = targetModel,
                activePersona = prefs.companionPersona,
                isUsingFallback = useFallback,
                statusNotice = null
            )
        }

        val result = aiRepository.connect(
            model = targetModel,
            resumeToken = tokenToResume,
            persona = prefs.companionPersona,
            expressiveVoice = prefs.expressiveVoiceEnabled,
            customPersonaPrompt = prefs.customPersonaPrompt
        )
        val resumeToken = result.getOrElse { err ->
            val errMsg = err.message.orEmpty()
            val isConfigOrAuth = errMsg.contains("app check", ignoreCase = true) ||
                errMsg.contains("google-services.json", ignoreCase = true) ||
                errMsg.contains("403") ||
                errMsg.contains("401")
            if (!isConfigOrAuth && !useFallback && prefs.fallbackModel != prefs.primaryModel) {
                return ensureConnected(useFallback = true)
            }
            _snapshot.update {
                it.copy(
                    connectionState = SessionConnectionState.ERROR,
                    statusNotice = errMsg.ifBlank { "Unable to connect live session." }
                )
            }
            throw err
        }

        val sessionId = existingId ?: sessionRepository.createSession(
            title = "Live Voice Session",
            modelId = targetModel.id,
            resumeToken = resumeToken
        )

        if (existingId != null) {
            sessionRepository.updateModel(sessionId, targetModel.id)
        }

        observeSessionMessages(sessionId)

        _snapshot.update {
            it.copy(
                activeSessionId = sessionId,
                connectionState = SessionConnectionState.CONNECTED,
                activeModel = targetModel,
                activePersona = prefs.companionPersona,
                isUsingFallback = useFallback,
                resumeToken = resumeToken,
                reconnectAttempts = 0,
                statusNotice = if (useFallback) {
                    "Connected to fallback ${targetModel.id}"
                } else {
                    null
                }
            )
        }
        return sessionId
    }

    private fun observeSessionMessages(sessionId: Long) {
        messageObserverJob?.cancel()
        messageObserverJob = scope.launch {
            sessionRepository.observeMessages(sessionId).collect { list ->
                val latestAssistant = list.lastOrNull { it.role == MessageRole.ASSISTANT }?.content.orEmpty()
                _snapshot.update {
                    it.copy(
                        messages = list,
                        lastAssistantReply = latestAssistant.ifBlank { it.lastAssistantReply }
                    )
                }
            }
        }
    }

    fun startSession() {
        scope.launch {
            runCatching { ensureConnected(useFallback = false) }
        }
    }

    fun sendPrompt(rawPrompt: String) {
        val prompt = rawPrompt.trim()
        if (prompt.isEmpty()) return

        // 1. Instant local command interception for explicit single-step Stop / exact Read All.
        if (isStopCommand(prompt)) {
            stopAutoRead(announce = true)
            interruptCurrentTurn(recordInterruption = true)
            return
        }

        if (isReadAllCommand(prompt)) {
            startAutoRead()
            return
        }

        scope.launch {
            try {
                // 2. Direct single-gesture commands (e.g., "scroll down", "go back") run instantly.
                val gestureLabel = handleDirectGestureCommand(prompt, silentIfNone = false)
                if (gestureLabel != null) {
                    _snapshot.update { it.copy(statusNotice = gestureLabel) }
                    return@launch
                }

                // 3. Stop any ongoing Read-All loop when user sends a fresh question.
                stopAutoRead(announce = false)

                // 4. Instant barge-in flush before starting the new turn.
                interruptCurrentTurn(recordInterruption = true)

                // 5. Update mood & persona dynamically from natural prompt phrasing (e.g., "act like my best friend").
                inferMoodFromUserText(prompt)
                val switchedPersona = detectAndApplyPersonaSwitch(prompt)

                val sessionId = ensureConnected(useFallback = _snapshot.value.isUsingFallback)

                // 6. Battery-smart on-demand screenshot: snap ONE clean frame only when user submits!
                val prefs = _settings.value
                var capturedFrame: CapturedFrame? = null
                var capturedNotice: String? = null
                var noSnapshotContextNote: String? = null

                if (prefs.captureMode == CaptureMode.ON_DEMAND && !prefs.privacyShieldActive) {
                    val outcome = captureBestSingleFrame(prefs)
                    when (outcome) {
                        is CaptureOutcome.Success -> {
                            capturedFrame = outcome.frame
                            recordFrameTelemetryOnly(outcome.frame, sessionId)
                            capturedNotice = "Snapshot attached (${String.format("%.1f", outcome.frame.jpegBytes.size / 1024f)} KB) · battery saved."
                        }
                        is CaptureOutcome.Unavailable -> {
                            if (looksLikeScreenQuery(prompt)) {
                                val helpMsg = "Can't see or scroll your screen yet because 'ScreenPulse Screen Control' is off in Android Accessibility Settings. Tap 'Enable Control' below (on Android 13+, first open App Info → ⋮ → Allow restricted settings), or switch to Live Video + Share Screen."
                                sessionRepository.appendMessage(
                                    ChatMessage(
                                        sessionId = sessionId,
                                        role = MessageRole.USER,
                                        content = prompt,
                                        modelId = _snapshot.value.activeModel.id,
                                        frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
                                    )
                                )
                                sessionRepository.appendMessage(
                                    ChatMessage(
                                        sessionId = sessionId,
                                        role = MessageRole.SYSTEM,
                                        content = helpMsg,
                                        modelId = _snapshot.value.activeModel.id,
                                        frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
                                    )
                                )
                                _snapshot.update {
                                    it.copy(
                                        isGenerating = false,
                                        streamingDraft = "",
                                        lastAssistantReply = helpMsg,
                                        statusNotice = "Screen Control is off — enable it to snap screenshots & scroll."
                                    )
                                }
                                return@launch
                            } else {
                                // Pure chat / emotional prompt works seamlessly even when Screen Control is off!
                                noSnapshotContextNote = "[System context: Screen Control is currently OFF so no screenshot is attached. Respond warmly and directly to the user's conversation or emotional request.]"
                                capturedNotice = switchedPersona?.let { "Switched to ${it.shortLabel} mode." }
                                    ?: "Chatting without screenshot (Screen Control is off)."
                            }
                        }
                        is CaptureOutcome.Failed -> {
                            if (looksLikeScreenQuery(prompt)) {
                                val errMsg = "Screenshot failed (${outcome.reason}). Please try again in a second."
                                sessionRepository.appendMessage(
                                    ChatMessage(
                                        sessionId = sessionId,
                                        role = MessageRole.SYSTEM,
                                        content = errMsg,
                                        modelId = _snapshot.value.activeModel.id,
                                        frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
                                    )
                                )
                                _snapshot.update {
                                    it.copy(
                                        isGenerating = false,
                                        streamingDraft = "",
                                        lastAssistantReply = errMsg,
                                        statusNotice = errMsg
                                    )
                                }
                                return@launch
                            } else {
                                noSnapshotContextNote = "[System context: Screenshot skipped temporarily. Respond naturally to the user's message.]"
                            }
                        }
                    }
                }

                if (switchedPersona != null && capturedNotice == null) {
                    capturedNotice = "${switchedPersona.title} active — expressive emotion on."
                }

                val frameCount = _snapshot.value.frameTelemetry.framesSent
                val isFirstUserMessage = _snapshot.value.messages.none { it.role == MessageRole.USER }

                sessionRepository.appendMessage(
                    ChatMessage(
                        sessionId = sessionId,
                        role = MessageRole.USER,
                        content = prompt,
                        modelId = _snapshot.value.activeModel.id,
                        frameCountAtTurn = frameCount
                    )
                )
                if (isFirstUserMessage) {
                    sessionRepository.updateTitle(sessionId, prompt)
                }

                _snapshot.update {
                    it.copy(
                        isGenerating = true,
                        streamingDraft = "",
                        statusNotice = capturedNotice
                    )
                }

                val promptToModel = buildString {
                    if (switchedPersona != null) {
                        append("[Persona Update: Immediately adopt ${switchedPersona.title} (${switchedPersona.subtitle}) and express genuine emotion in your voice, including laughter, warmth, sadness, or hype as fits the moment.] ")
                    }
                    if (noSnapshotContextNote != null) {
                        append(noSnapshotContextNote).append(' ')
                    }
                    append(prompt)
                }

                if (capturedFrame != null) {
                    aiRepository.sendSnapshotAndTextTurn(capturedFrame.jpegBytes, promptToModel)
                } else {
                    aiRepository.sendTextTurn(promptToModel)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                val errText = e.message?.takeIf { it.isNotBlank() } ?: "Live turn failed."
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        streamingDraft = "",
                        connectionState = SessionConnectionState.ERROR,
                        lastAssistantReply = errText,
                        statusNotice = errText
                    )
                }
            }
        }
    }

    /**
     * Autonomous non-skipping Read & Scroll Loop (e.g., "read all comments on this Reddit post").
     * Hides our overlay before every capture, reads new visible comments, waits for speech to finish,
     * scrolls down with configurable overlap (~32%), and stops on Stop command or end-of-page detection.
     */
    fun startAutoRead() {
        val service = ScreenPulseAccessibilityService.instance
        if (service == null) {
            val helpMsg = "To auto-read and scroll comments, turn on 'ScreenPulse Screen Control' in Android Accessibility Settings (tap 'Enable Control' below; on Android 13+, first tap App Info → ⋮ → Allow restricted settings)."
            _snapshot.update {
                it.copy(
                    lastAssistantReply = helpMsg,
                    statusNotice = "Enable Screen Control (Accessibility) to auto-read & scroll."
                )
            }
            return
        }
        if (_settings.value.privacyShieldActive) {
            _snapshot.update {
                it.copy(
                    lastAssistantReply = "Privacy Shield is currently active. Turn off Privacy Shield before starting Read All.",
                    statusNotice = "Turn off Privacy Shield before starting Read All."
                )
            }
            return
        }

        stopAutoRead(announce = false)
        autoReadJob = scope.launch {
            var previousFrame: CapturedFrame? = null
            var lastSnippet = ""
            var page = 0
            val maxPages = 40

            try {
                val sessionId = ensureConnected(useFallback = _snapshot.value.isUsingFallback)
                _snapshot.update {
                    it.copy(
                        isAutoReading = true,
                        autoReadPageIndex = 1,
                        autoReadStatus = "Starting Read All…",
                        statusNotice = "Read All active — say or tap Stop anytime."
                    )
                }

                sessionRepository.appendMessage(
                    ChatMessage(
                        sessionId = sessionId,
                        role = MessageRole.USER,
                        content = "Read all comments (auto-scroll without skipping)",
                        modelId = _snapshot.value.activeModel.id,
                        frameCountAtTurn = _snapshot.value.frameTelemetry.framesSent
                    )
                )

                while (page < maxPages) {
                    page++
                    val prefs = _settings.value
                    _snapshot.update {
                        it.copy(
                            isAutoReading = true,
                            autoReadPageIndex = page,
                            autoReadStatus = "Snapping page #$page (overlay hidden)…"
                        )
                    }

                    val frame = when (val outcome = captureBestSingleFrame(prefs)) {
                        is CaptureOutcome.Success -> outcome.frame
                        is CaptureOutcome.Failed -> {
                            _snapshot.update {
                                it.copy(
                                    lastAssistantReply = "Couldn't capture page #$page: ${outcome.reason}",
                                    statusNotice = "Screenshot error on page #$page: ${outcome.reason}"
                                )
                            }
                            null
                        }
                        is CaptureOutcome.Unavailable -> {
                            _snapshot.update {
                                it.copy(
                                    lastAssistantReply = "Screen Control disconnected during Read All.",
                                    statusNotice = "Screen Control disconnected. Stopped Read All."
                                )
                            }
                            null
                        }
                    } ?: break

                    if (previousFrame != null) {
                        val diff = frame.meanLuminanceDiff(previousFrame)
                        if (diff < BOTTOM_DIFF_THRESHOLD) {
                            _snapshot.update {
                                it.copy(
                                    isAutoReading = false,
                                    autoReadStatus = "",
                                    statusNotice = "Reached the end of the page after ${page - 1} screen(s)."
                                )
                            }
                            break
                        }
                    }
                    previousFrame = frame

                    recordFrameTelemetryOnly(frame, sessionId)

                    val prompt = if (page == 1) {
                        "Read aloud ALL visible comments or content on this screenshot carefully in order, without skipping any. Do NOT call scroll_screen or start_read_all during this turn because the app handles scrolling automatically after you finish. Skip UI buttons and ads. If you clearly see the end of the entire thread with no more comments below, end with $END_MARKER."
                    } else {
                        "I scrolled down with ~${prefs.scrollOverlapPercent}% overlap so nothing is skipped. Read ONLY the NEW comments or content below where you stopped last time. Do NOT repeat content already read (last read snippet: \"${lastSnippet.takeLast(140)}\"). Do NOT call scroll_screen during this turn. Skip UI buttons and ads. If the end of the thread is reached, end with $END_MARKER."
                    }

                    _snapshot.update {
                        it.copy(
                            isGenerating = true,
                            streamingDraft = "",
                            autoReadStatus = "Reading page #$page…"
                        )
                    }

                    val turnDeferred = CompletableDeferred<String>()
                    pendingTurnComplete = turnDeferred
                    aiRepository.sendSnapshotAndTextTurn(frame.jpegBytes, prompt)

                    val reply = withTimeoutOrNull(45_000L) {
                        turnDeferred.await()
                    }.orEmpty()
                    pendingTurnComplete = null

                    var waitMs = 0L
                    while ((_snapshot.value.isSpeaking || _snapshot.value.isGenerating) && waitMs < 40_000L) {
                        delay(150L)
                        waitMs += 150L
                    }

                    if (reply.contains(END_MARKER)) {
                        _snapshot.update {
                            it.copy(
                                isAutoReading = false,
                                autoReadStatus = "",
                                statusNotice = "Finished reading all comments ($page page(s))."
                            )
                        }
                        break
                    }

                    val cleaned = reply.replace(END_MARKER, "").trim()
                    if (cleaned.isNotBlank()) {
                        lastSnippet = cleaned.takeLast(160)
                    }

                    val overlap = _settings.value.scrollOverlapPercent
                    _snapshot.update {
                        it.copy(autoReadStatus = "Scrolling down (${overlap}% overlap)…")
                    }
                    val scrolled = service.scrollDown(overlapPercent = overlap)
                    if (!scrolled) {
                        _snapshot.update {
                            it.copy(statusNotice = "Scroll gesture was cancelled or blocked. Stopped Read All.")
                        }
                        break
                    }
                    delay(880L)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        statusNotice = e.message ?: "Read All interrupted."
                    )
                }
            } finally {
                pendingTurnComplete = null
                _snapshot.update {
                    it.copy(
                        isAutoReading = false,
                        autoReadStatus = ""
                    )
                }
            }
        }
    }

    fun stopAutoRead(announce: Boolean = true) {
        val wasReading = autoReadJob?.isActive == true || _snapshot.value.isAutoReading
        autoReadJob?.cancel()
        autoReadJob = null
        pendingTurnComplete?.cancel()
        pendingTurnComplete = null
        if (wasReading) {
            voiceEngine.stop()
            scope.launch { aiRepository.interrupt() }
            _snapshot.update {
                it.copy(
                    isAutoReading = false,
                    autoReadStatus = "",
                    isGenerating = false,
                    statusNotice = if (announce) "Stopped reading." else it.statusNotice
                )
            }
        }
    }

    fun performManualGesture(command: String) {
        scope.launch {
            val result = handleDirectGestureCommand(command, silentIfNone = true)
            if (result != null) {
                _snapshot.update { it.copy(statusNotice = result) }
            }
        }
    }

    private sealed interface CaptureOutcome {
        data class Success(val frame: CapturedFrame) : CaptureOutcome
        data class Failed(val reason: String) : CaptureOutcome
        data object Unavailable : CaptureOutcome
    }

    private suspend fun captureBestSingleFrame(prefs: AppSettings): CaptureOutcome {
        val service = ScreenPulseAccessibilityService.instance
        if (service != null) {
            val result = service.captureCleanScreenshot(
                maxWidth = prefs.maxFrameWidth,
                jpegQuality = prefs.jpegQuality,
                hideOverlay = prefs.hideOverlayDuringCapture
            )
            if (result.isSuccess) {
                val frame = result.getOrNull()
                if (frame != null) return CaptureOutcome.Success(frame)
            }
            val fallbackFrame = ScreenControlBridge.latestMediaProjectionFrame
            if (fallbackFrame != null) {
                return CaptureOutcome.Success(fallbackFrame)
            }
            return CaptureOutcome.Failed(
                result.exceptionOrNull()?.message ?: "Unable to capture screen."
            )
        }
        val mpFrame = ScreenControlBridge.latestMediaProjectionFrame
        return if (mpFrame != null) CaptureOutcome.Success(mpFrame) else CaptureOutcome.Unavailable
    }

    private suspend fun recordFrameTelemetryOnly(frame: CapturedFrame, sessionId: Long) {
        val now = System.currentTimeMillis()
        val currentTelemetry = _snapshot.value.frameTelemetry
        val newFrameCount = currentTelemetry.framesSent + 1
        _snapshot.update {
            it.copy(
                frameTelemetry = currentTelemetry.copy(
                    framesSent = newFrameCount,
                    lastFrameBytes = frame.jpegBytes.size,
                    lastFrameWidth = frame.width,
                    lastFrameHeight = frame.height,
                    lastFrameTimestampMs = now,
                    totalBytesSent = currentTelemetry.totalBytesSent + frame.jpegBytes.size
                )
            )
        }
        sessionRepository.updateFrameCount(sessionId, newFrameCount)
    }

    private suspend fun handleDirectGestureCommand(
        raw: String,
        silentIfNone: Boolean
    ): String? {
        val lower = raw.trim().lowercase().trimEnd('.', '!', '?')
        val service = ScreenPulseAccessibilityService.instance
        val overlap = _settings.value.scrollOverlapPercent

        val isExactSingleGesture = lower in setOf(
            "scroll", "scroll down", "scroll down a bit", "next page", "page down",
            "scroll up", "scroll up a bit", "go up", "previous page", "page up",
            "swipe left", "next tab",
            "swipe right", "previous tab",
            "go back", "back"
        )
        if (!isExactSingleGesture) return null
        if (service == null) {
            val helpMsg = "Screen Control is off, so I can't scroll yet. Tap 'Enable Control' below (on Android 13+, first open App Info → ⋮ → Allow restricted settings)."
            if (!silentIfNone) {
                _snapshot.update { it.copy(lastAssistantReply = helpMsg) }
            }
            return if (silentIfNone) null else "Enable Screen Control (Accessibility) to scroll/swipe."
        }

        return when (lower) {
            "scroll", "scroll down", "scroll down a bit", "next page", "page down" -> {
                if (service.scrollDown(overlap)) "Scrolled down ($overlap% overlap)." else "Scroll down failed."
            }
            "scroll up", "scroll up a bit", "go up", "previous page", "page up" -> {
                if (service.scrollUp(overlap)) "Scrolled up ($overlap% overlap)." else "Scroll up failed."
            }
            "swipe left", "next tab" -> {
                if (service.swipeLeft()) "Swiped left." else "Swipe left failed."
            }
            "swipe right", "previous tab" -> {
                if (service.swipeRight()) "Swiped right." else "Swipe right failed."
            }
            "go back", "back" -> {
                if (service.performBack()) "Pressed Back." else "Back action failed."
            }
            else -> null
        }
    }

    private fun isStopCommand(text: String): Boolean {
        val lower = text.trim().lowercase().trimEnd('.', '!', '?')
        return lower in setOf(
            "stop", "stop reading", "stop scrolling", "pause reading",
            "cancel", "quiet", "shut up", "that's enough", "enough"
        )
    }

    private fun isReadAllCommand(text: String): Boolean {
        val lower = text.trim().lowercase().trimEnd('.', '!', '?')
        return lower in setOf(
            "read all",
            "read all comments",
            "read all comments on this post",
            "read comments",
            "read the comments",
            "read every comment",
            "keep reading",
            "scroll and read",
            "read and scroll",
            "auto read",
            "read this whole post",
            "read the whole post"
        )
    }

    private fun looksLikeScreenQuery(prompt: String): Boolean {
        val lower = prompt.lowercase()
        val keywords = listOf(
            "screen", "what is this", "what's this", "what do you see", "look at",
            "read ", "comment", "post", "thread", "reddit", "facebook", "instagram",
            "scroll", "swipe", "tap", "click", "error", "page", "button", "photo",
            "image", "video", "summarize this", "explain this", "on my phone"
        )
        return keywords.any { it in lower }
    }

    private suspend fun detectAndApplyPersonaSwitch(prompt: String): CompanionPersona? {
        val lower = prompt.lowercase()
        val detected: Pair<CompanionPersona, String?>? = when {
            listOf("best friend", "bestie", "close friend", "my buddy", "my bro", "my sis").any { it in lower } &&
                listOf("act", "be ", "talk", "pretend", "speak", "treat me", "switch").any { it in lower } ->
                CompanionPersona.BEST_FRIEND to null

            listOf("hype coach", "my coach", "motivate me", "be a coach").any { it in lower } ->
                CompanionPersona.COACH to null

            listOf("calm listener", "gentle friend", "talk softly", "comfort me").any { it in lower } ->
                CompanionPersona.CALM_COMPANION to null

            listOf("normal assistant", "regular assistant", "back to assistant", "professional mode").any { it in lower } ->
                CompanionPersona.ASSISTANT to null

            lower.startsWith("act like ") || lower.startsWith("pretend to be ") || lower.startsWith("talk like ") ->
                CompanionPersona.CUSTOM to prompt

            else -> null
        }
        val (target, custom) = detected ?: return null
        preferencesManager.setCompanionPersona(target, custom)
        val initialMood = when (target) {
            CompanionPersona.BEST_FRIEND -> EmotionMood.WARM
            CompanionPersona.COACH -> EmotionMood.EXCITED
            CompanionPersona.CALM_COMPANION -> EmotionMood.CALM
            CompanionPersona.ASSISTANT -> EmotionMood.NEUTRAL
            CompanionPersona.CUSTOM -> EmotionMood.WARM
        }
        voiceEngine.setMood(initialMood)
        _snapshot.update { it.copy(activePersona = target, currentMood = initialMood) }
        return target
    }

    private fun inferMoodFromUserText(text: String) {
        val lower = text.lowercase()
        val mood = when {
            listOf("sad", "cry", "depressed", "lonely", "heartbroken", "hurt", "stressed", "anxious", "rough day", "bad day", "miss ").any { it in lower } ->
                EmotionMood.EMPATHETIC
            listOf("haha", "lol", "lmao", "funny", "joke", "laugh", "hilarious", "😂", "🤣").any { it in lower } ->
                EmotionMood.LAUGHING
            listOf("yay", "awesome", "amazing", "excited", "won", "celebrate", "lets go", "let's go", "🎉").any { it in lower } ->
                EmotionMood.EXCITED
            listOf("calm", "relax", "breathe", "sleep", "tired").any { it in lower } ->
                EmotionMood.CALM
            else -> null
        } ?: return
        voiceEngine.setMood(mood)
        _snapshot.update { it.copy(currentMood = mood) }
    }

    private fun inferMoodFromAssistantText(draft: String) {
        val lower = draft.lowercase()
        val mood = when {
            listOf("haha", "hehe", "😂", "that's hilarious", "cracking me up").any { it in lower } ->
                EmotionMood.LAUGHING
            listOf("i'm so sorry", "here for you", "hug", "heavy", "tough").any { it in lower } ->
                EmotionMood.EMPATHETIC
            else -> null
        } ?: return
        voiceEngine.setMood(mood)
        _snapshot.update { it.copy(currentMood = mood) }
    }

    fun switchPersona(persona: CompanionPersona, customPrompt: String? = null) {
        scope.launch {
            preferencesManager.setCompanionPersona(persona, customPrompt)
            val mood = when (persona) {
                CompanionPersona.BEST_FRIEND -> EmotionMood.WARM
                CompanionPersona.COACH -> EmotionMood.EXCITED
                CompanionPersona.CALM_COMPANION -> EmotionMood.CALM
                CompanionPersona.ASSISTANT -> EmotionMood.NEUTRAL
                CompanionPersona.CUSTOM -> EmotionMood.WARM
            }
            voiceEngine.setMood(mood)
            val wasConnected = _snapshot.value.connectionState == SessionConnectionState.CONNECTED && aiRepository.isConnected
            _snapshot.update {
                it.copy(
                    activePersona = persona,
                    currentMood = mood,
                    statusNotice = "${persona.title} mode active."
                )
            }
            if (wasConnected) {
                reconnectWithResumption(useFallbackModel = _snapshot.value.isUsingFallback)
            }
        }
    }

    fun setExpressiveVoiceEnabled(enabled: Boolean) {
        scope.launch {
            preferencesManager.setExpressiveVoiceEnabled(enabled)
            val wasConnected = _snapshot.value.connectionState == SessionConnectionState.CONNECTED && aiRepository.isConnected
            _snapshot.update {
                it.copy(
                    statusNotice = if (enabled) {
                        "Expressive emotional voice enabled."
                    } else {
                        "Neutral voice tone enabled."
                    }
                )
            }
            if (wasConnected) {
                reconnectWithResumption(useFallbackModel = _snapshot.value.isUsingFallback)
            }
        }
    }

    fun onDebugTokenUpdated() {
        scope.launch {
            if (_snapshot.value.connectionState == SessionConnectionState.CONNECTED || aiRepository.isConnected) {
                aiRepository.disconnect()
                _snapshot.update {
                    it.copy(
                        connectionState = SessionConnectionState.DISCONNECTED,
                        statusNotice = "App Check debug token updated — ready to reconnect."
                    )
                }
            }
        }
    }

    fun startMic() {
        scope.launch {
            val connected = runCatching { ensureConnected(useFallback = _snapshot.value.isUsingFallback) }
            if (connected.isFailure) return@launch

            val started = micStreamer.start(
                scope = scope,
                onChunk = { pcmBytes ->
                    aiRepository.sendAudioChunk(pcmBytes)
                },
                onError = { err ->
                    _snapshot.update {
                        it.copy(
                            isMicActive = false,
                            statusNotice = err
                        )
                    }
                }
            )
            _snapshot.update {
                it.copy(
                    isMicActive = started,
                    statusNotice = if (started) "Live mic active — speak naturally." else it.statusNotice
                )
            }
        }
    }

    fun stopMic() {
        micStreamer.stop()
        if (_snapshot.value.isMicActive) {
            _snapshot.update { it.copy(isMicActive = false) }
        }
    }

    fun interruptCurrentTurn(recordInterruption: Boolean = false) {
        val wasActive = _snapshot.value.isGenerating || _snapshot.value.isSpeaking
        voiceEngine.stop()
        scope.launch {
            aiRepository.interrupt()
            if (recordInterruption) {
                savePartialAssistantAsInterrupted()
            } else {
                assistantDraftBuffer.clear()
            }
        }
        _snapshot.update {
            it.copy(
                isGenerating = false,
                isSpeaking = false,
                streamingDraft = "",
                statusNotice = if (wasActive) "Response interrupted (barge-in)." else it.statusNotice
            )
        }
    }

    fun reconnectWithResumption(useFallbackModel: Boolean = false) {
        reconnectJob?.cancel()
        interruptCurrentTurn(recordInterruption = false)
        reconnectJob = scope.launch {
            val attempts = _snapshot.value.reconnectAttempts + 1
            _snapshot.update {
                it.copy(
                    connectionState = SessionConnectionState.RECONNECTING,
                    reconnectAttempts = attempts,
                    statusNotice = if (useFallbackModel) {
                        "Switching to fallback ${_settings.value.fallbackModel.id}…"
                    } else {
                        "Refreshing live session…"
                    }
                )
            }
            val backoffMs = (350L * attempts).coerceAtMost(1800L)
            delay(backoffMs)
            runCatching {
                ensureConnected(useFallback = useFallbackModel)
            }.onSuccess {
                val activeModel = _snapshot.value.activeModel
                val activePersona = _snapshot.value.activePersona
                _snapshot.update {
                    it.copy(statusNotice = "Live on ${activeModel.id} · ${activePersona.shortLabel} (${activeModel.defaultVoice}).")
                }
            }
        }
    }

    fun startNewSession() {
        val previousId = _snapshot.value.activeSessionId
        stopMic()
        interruptCurrentTurn(recordInterruption = false)
        messageObserverJob?.cancel()
        scope.launch {
            aiRepository.disconnect()
            if (previousId != null) {
                sessionRepository.endSession(previousId)
            }
            _snapshot.update {
                it.copy(
                    activeSessionId = null,
                    connectionState = SessionConnectionState.DISCONNECTED,
                    isUsingFallback = false,
                    isMicActive = false,
                    resumeToken = "",
                    reconnectAttempts = 0,
                    streamingDraft = "",
                    lastAssistantReply = "",
                    statusNotice = "Ready for a new live voice session.",
                    messages = emptyList()
                )
            }
        }
    }

    fun disconnectAll() {
        val previousId = _snapshot.value.activeSessionId
        reconnectJob?.cancel()
        stopMic()
        interruptCurrentTurn(recordInterruption = false)
        messageObserverJob?.cancel()
        scope.launch {
            aiRepository.disconnect()
            if (previousId != null) {
                sessionRepository.endSession(previousId)
            }
            _snapshot.update {
                it.copy(
                    activeSessionId = null,
                    connectionState = SessionConnectionState.DISCONNECTED,
                    isGenerating = false,
                    isSpeaking = false,
                    isMicActive = false,
                    streamingDraft = "",
                    frameTelemetry = FrameTelemetry(captureStatus = CaptureStatus.OFF),
                    statusNotice = "Disconnected cleanly."
                )
            }
        }
    }

    fun onCaptureStatusChanged(status: CaptureStatus) {
        if (status == CaptureStatus.OFF) {
            recentFrameTimestamps.clear()
        }
        _snapshot.update {
            it.copy(
                frameTelemetry = it.frameTelemetry.copy(
                    captureStatus = status,
                    actualFps = if (status == CaptureStatus.CAPTURING) it.frameTelemetry.actualFps else 0f
                )
            )
        }
    }

    fun onCompressedFrame(jpegBytes: ByteArray, width: Int, height: Int) {
        if (_settings.value.privacyShieldActive) {
            _snapshot.update {
                it.copy(
                    frameTelemetry = it.frameTelemetry.copy(
                        captureStatus = CaptureStatus.PRIVACY_SHIELD,
                        actualFps = 0f
                    )
                )
            }
            return
        }

        val now = System.currentTimeMillis()
        recentFrameTimestamps.addLast(now)
        while (recentFrameTimestamps.isNotEmpty() && now - recentFrameTimestamps.first() > 4000L) {
            recentFrameTimestamps.removeFirst()
        }
        val measuredFps = if (recentFrameTimestamps.size >= 2) {
            val spanSec = (now - recentFrameTimestamps.first()).coerceAtLeast(1L) / 1000f
            ((recentFrameTimestamps.size - 1) / spanSec).coerceIn(0f, 10f)
        } else {
            _settings.value.frameRateFps
        }

        val currentTelemetry = _snapshot.value.frameTelemetry
        val newFrameCount = currentTelemetry.framesSent + 1
        _snapshot.update {
            it.copy(
                frameTelemetry = currentTelemetry.copy(
                    captureStatus = CaptureStatus.CAPTURING,
                    framesSent = newFrameCount,
                    lastFrameBytes = jpegBytes.size,
                    lastFrameWidth = width,
                    lastFrameHeight = height,
                    lastFrameTimestampMs = now,
                    actualFps = measuredFps,
                    totalBytesSent = currentTelemetry.totalBytesSent + jpegBytes.size
                )
            )
        }

        scope.launch(Dispatchers.IO) {
            aiRepository.sendScreenFrame(jpegBytes, width, height)
            _snapshot.value.activeSessionId?.let { sessionId ->
                sessionRepository.updateFrameCount(sessionId, newFrameCount)
            }
        }
    }

    fun setOverlayActive(active: Boolean) {
        _snapshot.update { it.copy(overlayActive = active) }
    }

    fun toggleMute() {
        scope.launch {
            val next = !_settings.value.isMuted
            preferencesManager.setMuted(next)
            aiRepository.setAudioMuted(next)
            if (next) voiceEngine.stop()
        }
    }

    fun toggleVoiceOutput() {
        scope.launch {
            val next = !_settings.value.voiceOutputEnabled
            preferencesManager.setVoiceOutputEnabled(next)
            aiRepository.setAudioMuted(!next)
            if (!next) voiceEngine.stop()
        }
    }

    fun togglePrivacyShield() {
        scope.launch {
            preferencesManager.setPrivacyShield(!_settings.value.privacyShieldActive)
        }
    }

    fun switchPrimaryModel(model: LiveModelOption) {
        scope.launch {
            preferencesManager.setPrimaryModel(model)
            val wasConnected = _snapshot.value.connectionState == SessionConnectionState.CONNECTED
            _snapshot.update {
                it.copy(
                    activeModel = model,
                    isUsingFallback = false,
                    statusNotice = "Target model set to ${model.id} (${model.defaultVoice})."
                )
            }
            if (wasConnected) {
                reconnectWithResumption(useFallbackModel = false)
            }
        }
    }

    fun replayMessageVoice(text: String) {
        if (_settings.value.voiceOutputEnabled && !_settings.value.isMuted) {
            voiceEngine.speak(text)
        }
    }

    fun dismissNotice() {
        _snapshot.update { it.copy(statusNotice = null) }
    }

    companion object {
        private const val END_MARKER = "[END_OF_CONTENT]"
        private const val BOTTOM_DIFF_THRESHOLD = 1.8f
    }
}
