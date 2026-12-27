package com.example.data.live

import com.example.data.local.PreferencesManager
import com.example.data.local.SessionRepository
import com.example.data.model.AppSettings
import com.example.data.model.CaptureMode
import com.example.data.model.CaptureStatus
import com.example.data.model.ChatMessage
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
 * - Streams compressed screen frames continuously over the live socket
 * - Streams optional 16kHz PCM microphone input for hands-free voice chat
 * - Persists input & output transcripts cleanly to offline Room storage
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
                // Flush spoken user utterance when substantive text arrives cleanly.
                if (currentHeard.endsWith(".") || currentHeard.endsWith("?") || currentHeard.endsWith("!")) {
                    val lower = currentHeard.lowercase()
                    flushUserTranscript()
                    if (isReadAllCommand(lower)) {
                        startAutoRead()
                    } else {
                        handleDirectGestureCommand(lower, silentIfNone = true)
                    }
                }
            }

            is LiveServerEvent.OutputTranscriptDelta -> {
                flushUserTranscript()
                assistantDraftBuffer.append(event.delta)
                val draft = assistantDraftBuffer.toString()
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
                savePartialAssistantAsInterrupted()
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        streamingDraft = "",
                        connectionState = if (event.isTransient) {
                            SessionConnectionState.RECONNECTING
                        } else {
                            SessionConnectionState.ERROR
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
        if (existingId != null && current.connectionState == SessionConnectionState.CONNECTED && !useFallback) {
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
                isUsingFallback = useFallback,
                statusNotice = null
            )
        }

        val result = aiRepository.connect(targetModel, tokenToResume)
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

        // Instant local command interception for Stop / Read All / direct gestures.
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
                // Direct single-gesture commands (e.g., "scroll down", "go back") run instantly.
                val gestureLabel = handleDirectGestureCommand(prompt, silentIfNone = false)
                if (gestureLabel != null) {
                    _snapshot.update { it.copy(statusNotice = gestureLabel) }
                    return@launch
                }

                // Stop any ongoing Read-All loop when user sends a fresh question.
                stopAutoRead(announce = false)

                // Instant barge-in flush before starting the new turn.
                interruptCurrentTurn(recordInterruption = true)

                val sessionId = ensureConnected(useFallback = _snapshot.value.isUsingFallback)

                // Battery-smart on-demand screenshot: snap ONE clean frame only when user submits!
                val prefs = _settings.value
                var capturedFrame: CapturedFrame? = null
                var capturedNotice: String? = null

                if (prefs.captureMode == CaptureMode.ON_DEMAND && !prefs.privacyShieldActive) {
                    capturedFrame = captureBestSingleFrame(prefs)
                    if (capturedFrame == null) {
                        val helpMsg = "Can't take a screenshot yet because 'ScreenPulse Screen Control' is off in Android Accessibility Settings. Tap 'Enable Control' below (on Android 13+, first open App Info → ⋮ → Allow restricted settings), or switch to Live Video + Share Screen."
                        _snapshot.update {
                            it.copy(
                                isGenerating = false,
                                streamingDraft = "",
                                lastAssistantReply = helpMsg,
                                statusNotice = "Screen Control is off — enable it to snap screenshots on send."
                            )
                        }
                        return@launch
                    }
                    recordFrameTelemetryOnly(capturedFrame, sessionId)
                    capturedNotice = "Snapshot attached (${String.format("%.1f", capturedFrame.jpegBytes.size / 1024f)} KB) · battery saved."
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

                if (capturedFrame != null) {
                    aiRepository.sendSnapshotAndTextTurn(capturedFrame.jpegBytes, prompt)
                } else {
                    aiRepository.sendTextTurn(prompt)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _snapshot.update {
                    it.copy(
                        isGenerating = false,
                        streamingDraft = "",
                        connectionState = SessionConnectionState.ERROR,
                        statusNotice = e.message ?: "Live turn failed."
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

                    val frame = captureBestSingleFrame(prefs)
                    if (frame == null) {
                        _snapshot.update {
                            it.copy(
                                lastAssistantReply = "Couldn't capture a screenshot for page #$page.",
                                statusNotice = "Couldn't capture screen for page #$page. Stopped Read All."
                            )
                        }
                        break
                    }

                    // Bottom-of-page detection via luminance fingerprint diff.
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
                        "Read aloud ALL visible comments or content on this screenshot carefully in order, without skipping any. Skip UI buttons and ads. If you clearly see the end of the entire thread with no more comments below, end with $END_MARKER."
                    } else {
                        "I scrolled down with ~${prefs.scrollOverlapPercent}% overlap so nothing is skipped. Read ONLY the NEW comments or content below where you stopped last time. Do NOT repeat content already read (last read snippet: \"${lastSnippet.takeLast(140)}\"). Skip UI buttons and ads. If the end of the thread is reached, end with $END_MARKER."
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

                    // Wait for Gemini's spoken PCM audio to finish draining before scrolling.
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

                    // Scroll down with deliberate overlap so zero comments are skipped.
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
                    // Allow scroll inertia and lazy-loaded comments to settle cleanly.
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

    private suspend fun captureBestSingleFrame(prefs: AppSettings): CapturedFrame? {
        val service = ScreenPulseAccessibilityService.instance
        if (service != null) {
            val result = service.captureCleanScreenshot(
                maxWidth = prefs.maxFrameWidth,
                jpegQuality = prefs.jpegQuality,
                hideOverlay = prefs.hideOverlayDuringCapture
            )
            if (result.isSuccess) {
                return result.getOrNull()
            }
        }
        return ScreenControlBridge.latestMediaProjectionFrame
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
        val lower = raw.trim().lowercase()
        val service = ScreenPulseAccessibilityService.instance
        val overlap = _settings.value.scrollOverlapPercent

        val isGesture = lower in setOf(
            "scroll", "scroll down", "scroll down a bit", "next page", "page down",
            "scroll up", "scroll up a bit", "go up", "previous page", "page up",
            "swipe left", "next tab",
            "swipe right", "previous tab",
            "go back", "back"
        )
        if (!isGesture) return null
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
        val lower = text.trim().lowercase()
        return listOf(
            "read all comments",
            "read comments",
            "read the comments",
            "read all",
            "read every comment",
            "keep reading",
            "scroll and read",
            "read and scroll",
            "read this whole post",
            "read the whole post",
            "auto read"
        ).any { lower.contains(it) }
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
                    statusNotice = if (started) "Live mic active — speak anytime." else it.statusNotice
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
                        "Reconnecting live session…"
                    }
                )
            }
            val backoffMs = (350L * attempts).coerceAtMost(1800L)
            delay(backoffMs)
            runCatching {
                ensureConnected(useFallback = useFallbackModel)
            }.onSuccess {
                val activeModel = _snapshot.value.activeModel
                _snapshot.update {
                    it.copy(statusNotice = "Live on ${activeModel.id} (voice: ${activeModel.defaultVoice}).")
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
