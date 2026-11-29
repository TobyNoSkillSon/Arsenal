//
//  GenerationTypes.swift
//  MLXAudioCore
//
//  Common types for audio generation shared across TTS, STT, and STS models.
//

import Foundation
@preconcurrency import MLX

// MARK: - Generation Info

/// Information about the audio generation process.
public struct AudioGenerationInfo: Sendable {
    public let promptTokenCount: Int
    public let generationTokenCount: Int
    public let prefillTime: TimeInterval
    public let generateTime: TimeInterval
    public let tokensPerSecond: Double
    public let peakMemoryUsage: Double

    public init(
        promptTokenCount: Int,
        generationTokenCount: Int,
        prefillTime: TimeInterval,
        generateTime: TimeInterval,
        tokensPerSecond: Double,
        peakMemoryUsage: Double
    ) {
        self.promptTokenCount = promptTokenCount
        self.generationTokenCount = generationTokenCount
        self.prefillTime = prefillTime
        self.generateTime = generateTime
        self.tokensPerSecond = tokensPerSecond
        self.peakMemoryUsage = peakMemoryUsage
    }

    public var summary: String {
        """
        Prompt:     \(promptTokenCount) tokens, \(String(format: "%.2f", Double(promptTokenCount) / max(prefillTime, 0.001))) tokens/s, \(String(format: "%.3f", prefillTime))s
        Generation: \(generationTokenCount) tokens, \(String(format: "%.2f", tokensPerSecond)) tokens/s, \(String(format: "%.3f", generateTime))s
        Peak Memory Usage: \(peakMemoryUsage) GB
        """
    }
}

// MARK: - Generation Events

/// Events emitted during audio generation.
public enum AudioGeneration: Sendable {
    /// A generated token ID
    case token(Int)
    /// Generation statistics
    case info(AudioGenerationInfo)
    /// Generated audio chunk. Concatenate repeated values for the complete waveform.
    case audio(MLXArray)
    /// Fractional progress through generation (0-1). Emitted by models with a
    /// deterministic step count (e.g. diffusion denoise steps), where the
    /// fraction is exact rather than an estimate.
    case progress(Double)
}

// MARK: - Generation Errors

/// Errors that can occur during audio generation.
public enum AudioGenerationError: Error, LocalizedError {
    case modelNotInitialized(String)
    case generationFailed(String)
    case invalidInput(String)
    case audioDecodingFailed(String)
    case audioEncodingFailed(String)

    public var errorDescription: String? {
        switch self {
        case .modelNotInitialized(let message):
            return "Model not initialized: \(message)"
        case .generationFailed(let message):
            return "Generation failed: \(message)"
        case .invalidInput(let message):
            return "Invalid input: \(message)"
        case .audioDecodingFailed(let message):
            return "Audio decoding failed: \(message)"
        case .audioEncodingFailed(let message):
            return "Audio encoding failed: \(message)"
        }
    }
}

// MARK: - Token Configuration Protocol
