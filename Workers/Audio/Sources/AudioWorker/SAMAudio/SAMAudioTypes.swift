import Foundation
import MLX

/// ODE method used during SAMAudio generation.
public enum SAMAudioODEMethod: String, Codable, Sendable {
    case midpoint
    case euler
}

/// ODE solver options for SAMAudio inference.
public struct SAMAudioODEOptions: Codable, Sendable {
    public var method: SAMAudioODEMethod
    public var stepSize: Float

    enum CodingKeys: String, CodingKey {
        case method
        case stepSize = "step_size"
    }

    public init(method: SAMAudioODEMethod = .midpoint, stepSize: Float = 2.0 / 32.0) {
        self.method = method
        self.stepSize = stepSize
    }

    public static let `default` = SAMAudioODEOptions()
}

/// Temporal anchor tuple used to hint where a target event appears in audio.
public typealias SAMAudioAnchor = (token: String, startTime: Float, endTime: Float)

/// Full-audio separation output.
public struct SAMAudioSeparationResult: @unchecked Sendable {
    public var target: [MLXArray]
    public var residual: [MLXArray]
    public var noise: MLXArray?
    public var peakMemoryGB: Float?

    public init(
        target: [MLXArray],
        residual: [MLXArray],
        noise: MLXArray? = nil,
        peakMemoryGB: Float? = nil
    ) {
        self.target = target
        self.residual = residual
        self.noise = noise
        self.peakMemoryGB = peakMemoryGB
    }
}
