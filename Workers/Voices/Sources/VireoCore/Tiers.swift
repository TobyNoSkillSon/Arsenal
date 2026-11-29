import Foundation

/// One load's cell: a tier (16/8/4), a flavour (Standard: stock MLX; Optimized: our gated components) and, for
/// Optimized, a mode (Exact: only components bit-identical to stock; Fast: every gate-passing component). A load
/// builds its engine configuration from it (`FastPathComponents.overrides`).
public struct ModelCell: Codable, Equatable, Hashable, Sendable {
    public var tier: String
    public var flavour: String
    public var mode: String

    public init(tier: String, flavour: String, mode: String) { self.tier = tier; self.flavour = flavour; self.mode = mode }

    public var isStandard: Bool { flavour == "standard" }
}

/// Every gated fast-path component, its switch and whether its output is bit-identical to stock.
/// `metadata/models.json` `optimized {exact, fast}` lists these ids per model.
public enum FastPathComponents {
    public struct Component: Equatable, Sendable {
        public let id: String
        /// The model-path switch that turns it off with "0".
        public let switchName: String
        public let exact: Bool
    }

    public static let all: [Component] = [
        .init(id: "qwen-fused-rope", switchName: "VIREO_QWEN_FAST_ROPE", exact: true),
        .init(id: "qwen-predictor-tables", switchName: "VIREO_QWEN_FAST_TABLES", exact: true),
        .init(id: "qwen-fused-sampler", switchName: "VIREO_QWEN_FAST_SAMPLER", exact: true),
        .init(id: "breeze-lazy-frames", switchName: "VIREO_BREEZE_LAZY", exact: true),
        .init(id: "breeze-streaming-decode", switchName: "VIREO_BREEZE_STREAM", exact: false),
        .init(id: "breeze-depth-kv-cache", switchName: "VIREO_BREEZE_DEPTH_CACHE", exact: false),
        .init(id: "breeze-fused-depth-step", switchName: "VIREO_BREEZE_FUSED", exact: false),
        .init(id: "kokoro-host-alignment", switchName: "VIREO_KOKORO_ALIGN", exact: true),
        .init(id: "kokoro-conv-weight-cache", switchName: "VIREO_KOKORO_CONV_CACHE", exact: true),
        .init(id: "kokoro-fused-lstm", switchName: "VIREO_KOKORO_LSTM", exact: true),
        .init(id: "kokoro-fp16-decoder", switchName: "VIREO_KOKORO_HALF", exact: false),
    ]
    /// Lab candidates that are off unless set to "1"; never part of a shipped recipe (forced "0" in Exact).
    public static let labOptIns = ["VIREO_BREEZE_CFG_BATCH", "VIREO_BREEZE_SMALLM"]
    /// Set in Exact: every exact component's self-test demands bit-identity (some allow a tolerance otherwise).
    public static let exactSwitch = "VIREO_EXACT"

    /// Model-path switches a load of `cell` sets over the process environment: Standard forces stock, Exact turns
    /// every inexact component and lab candidate off and demands identity, Fast adds nothing.
    public static func overrides(_ cell: ModelCell) -> [String: String] {
        if cell.isStandard { return ["VIREO_FORCE_STOCK": "1"] }
        guard cell.mode == "exact" else { return [:] }
        var o = [exactSwitch: "1"]
        for c in all where !c.exact { o[c.switchName] = "0" }
        for name in labOptIns { o[name] = "0" }
        return o
    }
}
