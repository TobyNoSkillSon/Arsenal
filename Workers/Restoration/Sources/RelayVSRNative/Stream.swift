// SPDX-License-Identifier: Apache-2.0. MLX-Swift port of kopperx/RelayVSR @ e8567733 (see PORTED-FROM.md).
// The relay (`refvsr_inference/runtime/streaming.py` `CollaborativeFrameStream`): Wan makes a latent only for
// keyframes 0, K−1, 2(K−1), …; each window of K frames between two keyframes is decoded by Flash against both
// endpoints with a fresh frame history. Windows overlap by one frame: the shared keyframe is decoded again at the
// start of the next window to seed its history, and emitted only once. The last window ends at the last frame.
import Foundation
import MLX
import MLXRandom

public final class RelayVSRPipeline {
    public let wan: WanDiT
    public let flash: FlashDecoder
    private var bilinear: [String: (MLXArray, MLXArray)] = [:]
    public init(wan: WanDiT, flash: FlashDecoder) { self.wan = wan; self.flash = flash }

    /// The Wan input: the padded LR frame (1, H, W, 3) in [−1, 1] enlarged 4× bilinearly (align_corners = False).
    public func wanInput(_ lr: MLXArray) -> MLXArray {
        let (h, w) = (lr.dim(1), lr.dim(2)), key = "\(h)x\(w)"
        if bilinear[key] == nil { bilinear[key] = (RelayVSRResize.bilinear(inN: h, scale: 4), RelayVSRResize.bilinear(inN: w, scale: 4)) }
        let (my, mx) = bilinear[key]!
        return RelayVSRResize.apply(lr[0], y: my, x: mx).expandedDimensions(axis: 0)
    }

    /// One keyframe: latent = noise − prediction (one Euler step from σ = 1 to 0), in the compute dtype.
    public func keyframe(_ lr: MLXArray, noise: MLXArray, state: WanStreamState) -> MLXArray {
        let pred = wan.step(lq: wanInput(lr.asType(wan.projOut.weight.dtype)), noise: noise, state: state)
        return (noise.asType(.float32) - pred.asType(.float32)).asType(wan.projOut.weight.dtype)
    }
}

public final class RelayVSRStream {
    /// LR frames are padded right and bottom (edge) to this multiple, as the maker's `prepare_lr` does.
    public static let stride = 8
    public let pipeline: RelayVSRPipeline
    public let window: Int
    let noise: (Int) -> MLXArray
    let check: () throws -> Void
    private let wanState: WanStreamState
    private var start: (frame: MLXArray, condition: FlashCondition)?
    private var pending: [MLXArray] = []
    private var firstWindow = true
    public private(set) var keyframes = 0
    /// Frames decoded so far, emitted or not (the overlap frame of each later window is decoded twice).
    public private(set) var decoded = 0

    /// `interval`: frames from one keyframe to the next (the maker's `window_size − 1`, default 15).
    /// `noise(j)`: noise for keyframe j, (1, H/4, W/4, 48); defaults to a normal draw from (seed, j).
    /// `check`: runs before every keyframe and every frame decode (the host's cancellation check).
    public init(
        pipeline: RelayVSRPipeline, height: Int, width: Int, interval: Int = 15, seed: UInt64 = 0, noise: ((Int) -> MLXArray)? = nil,
        check: @escaping () throws -> Void = {}
    ) {
        precondition(interval >= 1 && height % Self.stride == 0 && width % Self.stride == 0)
        self.pipeline = pipeline; window = interval + 1; self.check = check
        let shape = [1, height / 4, width / 4, pipeline.wan.config.inChannels]
        self.noise = noise ?? { j in MLXRandom.normal(shape, key: MLXRandom.key((seed << 20) &+ UInt64(j))) }
        wanState = pipeline.wan.makeState()
    }

    /// FP16 overflow or a broken input shows as non-finite values: fail instead of writing garbage frames.
    static func requireFinite(_ x: MLXArray, _ what: String) throws {
        guard MLX.all(MLX.isFinite(x)).item(Bool.self) else {
            throw RelayVSRError("RelayVSR produced non-finite values in \(what); run it at bf16 or with a smaller frame.")
        }
    }

    private func keyframe(_ lr: MLXArray) throws -> FlashCondition {
        try check()
        let latent = pipeline.keyframe(lr, noise: noise(keyframes), state: wanState)
        try Self.requireFinite(latent, "the Wan latent of keyframe \(keyframes)")
        if pipeline.wan.monitorResiduals, let peak = pipeline.wan.residualPeak { eval(peak) }
        keyframes += 1
        let condition = pipeline.flash.prepare(latent: latent)
        eval(condition.keys + condition.values)
        return condition
    }

    /// Decode the buffered window [start, pending…] against its end keyframe; returns the frames to emit.
    private func flush() throws -> [MLXArray] {
        guard let start else { return [] }
        let frames = [start.frame] + pending
        guard frames.count > 1 || firstWindow else { return [] }
        let end = frames.count > 1 ? (frames.last!, try keyframe(frames.last!)) : start
        let state = pipeline.flash.begin(start: start.condition, end: end.1)
        var out: [MLXArray] = []
        for (offset, frame) in frames.enumerated() {
            try check()
            let y = pipeline.flash.decode(frame, state: state)
            decoded += 1
            if firstWindow || offset > 0 {
                eval(y)
                try Self.requireFinite(y, "decoded frame \(out.count) of a window")
                out.append(y)
            } else {
                eval(state.historyK.compactMap { $0 } + state.historyV.compactMap { $0 })
            }
        }
        firstWindow = false
        self.start = (end.0, end.1)
        pending = []
        return out
    }

    /// Push one padded LR frame (1, H, W, 3) in [−1, 1]; returns finished output frames (1, 4H, 4W, 3) in order.
    public func push(_ lr: MLXArray) throws -> [MLXArray] {
        if start == nil {
            start = (lr, try keyframe(lr))
            return []
        }
        pending.append(lr)
        return pending.count == window - 1 ? try flush() : []
    }

    /// The clip ended: decode the last (possibly short) window.
    public func finish() throws -> [MLXArray] { try flush() }
}
