package com.example.data.live

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Low-latency streaming PCM player for Gemini Live native audio output (24kHz, 16-bit mono PCM).
 * Supports instant barge-in interruption by pausing and flushing the AudioTrack buffer immediately.
 */
class PcmAudioPlayer(
    private val sampleRateHz: Int = 24_000
) {
    private val writerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "ScreenPulsePcmOut").apply { priority = Thread.MAX_PRIORITY }
    }

    private var audioTrack: AudioTrack? = null
    private val isMutedFlag = AtomicBoolean(false)
    private val _isPlaying = MutableStateFlow(false)
    val isPlaying: StateFlow<Boolean> = _isPlaying.asStateFlow()

    @Volatile
    private var lastWriteTimestampMs = 0L

    private fun ensureTrack(): AudioTrack? {
        val existing = audioTrack
        if (existing != null && existing.state == AudioTrack.STATE_INITIALIZED) {
            return existing
        }
        return try {
            val minBuffer = AudioTrack.getMinBufferSize(
                sampleRateHz,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            ).coerceAtLeast(sampleRateHz / 5)

            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANT)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sampleRateHz)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setBufferSizeInBytes(minBuffer * 2)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .apply {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                    }
                }
                .build()
            track.play()
            audioTrack = track
            track
        } catch (e: Exception) {
            Log.e(TAG, "Failed creating AudioTrack", e)
            null
        }
    }

    fun setMuted(muted: Boolean) {
        isMutedFlag.set(muted)
        if (muted) {
            flush()
        }
    }

    fun enqueue(pcmBytes: ByteArray) {
        if (pcmBytes.isEmpty() || isMutedFlag.get()) return
        writerExecutor.execute {
            if (isMutedFlag.get()) return@execute
            val track = ensureTrack() ?: return@execute
            try {
                if (track.playState != AudioTrack.PLAYSTATE_PLAYING) {
                    track.play()
                }
                _isPlaying.value = true
                lastWriteTimestampMs = System.currentTimeMillis()
                track.write(pcmBytes, 0, pcmBytes.size, AudioTrack.WRITE_BLOCKING)
            } catch (e: Exception) {
                Log.w(TAG, "PCM write error", e)
                _isPlaying.value = false
            }
        }
    }

    fun markTurnComplete() {
        writerExecutor.execute {
            val elapsed = System.currentTimeMillis() - lastWriteTimestampMs
            if (elapsed > 350L) {
                _isPlaying.value = false
            } else {
                // Brief tail so the final phoneme finishes smoothly before indicator turns off.
                runCatching { Thread.sleep(320L) }
                _isPlaying.value = false
            }
        }
    }

    fun flush() {
        _isPlaying.value = false
        try {
            audioTrack?.let { track ->
                if (track.state == AudioTrack.STATE_INITIALIZED) {
                    track.pause()
                    track.flush()
                    track.play()
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "AudioTrack flush failed", e)
        }
    }

    fun release() {
        _isPlaying.value = false
        try {
            audioTrack?.pause()
            audioTrack?.flush()
            audioTrack?.release()
        } catch (e: Exception) {
            Log.w(TAG, "AudioTrack release failed", e)
        } finally {
            audioTrack = null
            writerExecutor.shutdownNow()
        }
    }

    companion object {
        private const val TAG = "PcmAudioPlayer"
    }
}
