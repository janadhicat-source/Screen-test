package com.example.data.model

enum class LiveModelOption(
    val id: String,
    val displayName: String,
    val badge: String,
    val defaultVoice: String,
    val description: String
) {
    GEMINI_4_LIVE(
        id = "gemini-4-live",
        displayName = "Gemini 4 Live",
        badge = "PRIMARY",
        defaultVoice = "Fola",
        description = "Real-time bidirectional Live WebSocket model with instant voice, vision & barge-in."
    ),
    GEMINI_3_8_LIVE(
        id = "gemini-3.8-live",
        displayName = "Gemini 3.8 Live",
        badge = "FALLBACK",
        defaultVoice = "Puck",
        description = "Fast Live API fallback model (also compatible with Agent Platform endpoints)."
    );

    companion object {
        fun fromId(id: String): LiveModelOption = when (id) {
            "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-4-live" -> GEMINI_4_LIVE
            "gemini-3.5-flash-lite", "gemini-3.8-live" -> GEMINI_3_8_LIVE
            else -> GEMINI_4_LIVE
        }
    }
}

enum class CompanionPersona(
    val shortLabel: String,
    val title: String,
    val subtitle: String
) {
    ASSISTANT(
        shortLabel = "Assistant",
        title = "Smart Assistant",
        subtitle = "Clear, sharp, helpful screen & voice companion"
    ),
    BEST_FRIEND(
        shortLabel = "Best Friend",
        title = "Ride-or-Die Bestie",
        subtitle = "Warm, playful best friend with genuine laughter, empathy & real emotion"
    ),
    COACH(
        shortLabel = "Hype Coach",
        title = "Encouraging Coach",
        subtitle = "Upbeat, motivating energy that celebrates your wins"
    ),
    CALM_COMPANION(
        shortLabel = "Calm",
        title = "Gentle Confidant",
        subtitle = "Soft-spoken, soothing, deeply empathetic listener"
    ),
    CUSTOM(
        shortLabel = "Custom",
        title = "Custom Vibe",
        subtitle = "Follows any personality or role you tell it in chat"
    )
}

enum class EmotionMood(val label: String) {
    NEUTRAL("Balanced"),
    WARM("Warm"),
    LAUGHING("Laughing"),
    EMPATHETIC("Empathetic"),
    EXCITED("Hyped"),
    SAD("Gentle / Sad"),
    CALM("Calm");

    companion object {
        fun fromTag(raw: String?): EmotionMood {
            val lower = raw?.trim()?.lowercase().orEmpty()
            return when {
                "laugh" in lower || "funny" in lower || "playful" in lower || "happy" in lower || "joy" in lower -> LAUGHING
                "sad" in lower || "hurt" in lower || "comfort" in lower || "crying" in lower || "down" in lower -> SAD
                "empath" in lower || "care" in lower || "sorry" in lower || "support" in lower -> EMPATHETIC
                "excit" in lower || "hype" in lower || "pump" in lower || "thrill" in lower -> EXCITED
                "calm" in lower || "sooth" in lower || "peace" in lower || "gentle" in lower -> CALM
                "warm" in lower || "friend" in lower || "affection" in lower -> WARM
                else -> NEUTRAL
            }
        }
    }
}

enum class SessionConnectionState(val label: String) {
    DISCONNECTED("Standby"),
    CONNECTING("Connecting…"),
    CONNECTED("Connected"),
    RECONNECTING("Reconnecting…"),
    ERROR("Attention")
}

enum class CaptureMode(val label: String, val shortLabel: String) {
    ON_DEMAND("On-Demand Snapshot", "Snapshot"),
    CONTINUOUS("Continuous Live Video", "Live Video")
}

enum class CaptureStatus(val label: String) {
    OFF("Off"),
    CAPTURING("Sharing"),
    PAUSED("Paused"),
    PRIVACY_SHIELD("Privacy Shield")
}

enum class MessageRole {
    USER,
    ASSISTANT,
    SYSTEM
}

enum class ThemeMode(val label: String) {
    DARK("Obsidian"),
    LIGHT("Daylight"),
    SYSTEM("System")
}

data class FrameTelemetry(
    val captureStatus: CaptureStatus = CaptureStatus.OFF,
    val framesSent: Int = 0,
    val lastFrameBytes: Int = 0,
    val lastFrameWidth: Int = 0,
    val lastFrameHeight: Int = 0,
    val lastFrameTimestampMs: Long = 0L,
    val actualFps: Float = 0f,
    val totalBytesSent: Long = 0L
) {
    val lastFrameKb: String
        get() = if (lastFrameBytes > 0) "${(lastFrameBytes / 1024f).let { String.format("%.1f", it) }} KB" else "—"

    val totalMb: String
        get() = String.format("%.2f MB", totalBytesSent / (1024f * 1024f))
}

data class AppSettings(
    val primaryModel: LiveModelOption = LiveModelOption.GEMINI_4_LIVE,
    val fallbackModel: LiveModelOption = LiveModelOption.GEMINI_3_8_LIVE,
    val companionPersona: CompanionPersona = CompanionPersona.ASSISTANT,
    val expressiveVoiceEnabled: Boolean = true,
    val customPersonaPrompt: String = "",
    val captureMode: CaptureMode = CaptureMode.ON_DEMAND,
    val scrollOverlapPercent: Int = 32,
    val hideOverlayDuringCapture: Boolean = true,
    val frameRateFps: Float = 1.0f,
    val jpegQuality: Int = 68,
    val maxFrameWidth: Int = 720,
    val voiceOutputEnabled: Boolean = true,
    val isMuted: Boolean = false,
    val speechRate: Float = 1.05f,
    val privacyShieldActive: Boolean = false,
    val autoBubbleOnLeave: Boolean = true,
    val includeTranscripts: Boolean = true,
    val themeMode: ThemeMode = ThemeMode.DARK
)

data class ChatMessage(
    val id: Long = 0L,
    val sessionId: Long = 0L,
    val role: MessageRole,
    val content: String,
    val timestampMs: Long = System.currentTimeMillis(),
    val modelId: String = LiveModelOption.GEMINI_4_LIVE.id,
    val isPlaceholder: Boolean = false,
    val wasInterrupted: Boolean = false,
    val frameCountAtTurn: Int = 0
)

data class SessionSummary(
    val id: Long,
    val title: String,
    val modelId: String,
    val startedAtMs: Long,
    val endedAtMs: Long?,
    val messageCount: Int,
    val framesProcessed: Int,
    val resumeToken: String
)

data class LiveSessionSnapshot(
    val activeSessionId: Long? = null,
    val connectionState: SessionConnectionState = SessionConnectionState.DISCONNECTED,
    val activeModel: LiveModelOption = LiveModelOption.GEMINI_4_LIVE,
    val activePersona: CompanionPersona = CompanionPersona.ASSISTANT,
    val currentMood: EmotionMood = EmotionMood.WARM,
    val isUsingFallback: Boolean = false,
    val isGenerating: Boolean = false,
    val isSpeaking: Boolean = false,
    val isMicActive: Boolean = false,
    val isAutoReading: Boolean = false,
    val autoReadPageIndex: Int = 0,
    val autoReadStatus: String = "",
    val accessibilityConnected: Boolean = false,
    val resumeToken: String = "",
    val reconnectAttempts: Int = 0,
    val streamingDraft: String = "",
    val lastAssistantReply: String = "",
    val statusNotice: String? = null,
    val isPlaceholderBackend: Boolean = false,
    val overlayActive: Boolean = false,
    val frameTelemetry: FrameTelemetry = FrameTelemetry(),
    val messages: List<ChatMessage> = emptyList()
)
