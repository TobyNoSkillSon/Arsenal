// Per-model reporting of which optimized paths are active on this Mac (shown in /status and the app).
import Foundation

/// "fast" when a validated fast tokenizer is active, "library" when the swift-transformers fallback is used.
public protocol TokenizerPathReporting { var tokenizerPath: String { get } }

/// A model with Verdict's optimized inference path (fast tokenizer + windowed attention, each validated at load) and
/// the stock MLX path (swift-transformers tokenizer, stock attention). The helper switches a model to stock when the
/// optimized path fails during inference, for the rest of that model's lifetime.
public protocol InferencePathSwitching: AnyObject {
    /// True while any optimized component (fast tokenizer or windowed attention) serves requests.
    var optimizedPathActive: Bool { get }
    /// `true`: serve requests on the stock path (loads the library tokenizer on first use; throws if it cannot).
    /// `false`: back to the optimized components validated at load. Clears per-question caches either way.
    func useStockPath(_ stock: Bool) throws
}

/// Which Linears run on the family small-M GEMM (SmallMRoute) and why: /status `optimizations.smallm`.
public protocol SmallMReporting { var smallMPath: String { get } }
