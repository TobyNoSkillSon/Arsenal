// SPDX-License-Identifier: MIT
// Arsenal: upstream's HV2 weight streaming (xocialize/mlx-block-stream-swift) is not linked. These stand-ins keep the
// ported DiT and pipeline compiling unchanged; streaming is opt-in upstream (a granule directory must be supplied) and
// Arsenal never supplies one, so constructing a streamer throws and every run takes the resident path.
import Foundation
import MLX

public struct BlockStreamingOptions {
    public enum GatePolicy { case auto, forceStream }
    public var gatePolicy: GatePolicy = .auto
    public init() {}
}

public struct WeightStreamingUnavailable: Error, CustomStringConvertible {
    public var description: String { "LTX weight streaming is not part of Arsenal's port" }
}

public final class LTXBlockStreamer: @unchecked Sendable {
    public init(granuleDir: URL, options: BlockStreamingOptions = .init()) throws { throw WeightStreamingUnavailable() }
    public var numGroups: Int { 0 }
    public var gateSuspended = false
    public var gateEvaluationThresholdTokens = 0
    public func blockRange(_ group: Int) -> Range<Int> { 0..<0 }
    public func ensureActive() {}
    @discardableResult public func acquireGroup() -> Int { 0 }
    public func releaseGroup() {}
    public func beginForward(tokens: Int) {}
    public func endForward() {}
    public func finish() {}
    func bindStore(checkpoint: URL, computeDtype: DType) throws -> DiTWeightStore { throw WeightStreamingUnavailable() }
}
