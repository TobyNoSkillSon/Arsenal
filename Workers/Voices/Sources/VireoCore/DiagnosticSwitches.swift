import Foundation

/// The `VIREO_*` environment switches that change what a model computes. The engines' `FastPath` reads only these
/// (anything else traps there), and every one that is set is part of the fast-path verdict key.
public enum DiagnosticSwitches {
    /// Families of switches that change which optimized components run.
    public static let modelPathPrefixes = ["VIREO_REUSE_", "VIREO_BREEZE_", "VIREO_QWEN_FAST_", "VIREO_SA3_", "VIREO_POCKET_", "VIREO_KOKORO_", "VIREO_SAM_"]
    /// Other switches that change what a model computes (stock/fast choice, shaders, Exact mode).
    public static let modelPath: Set<String> = ["VIREO_KERNELS", "VIREO_FORCE_STOCK", "VIREO_METALLIB", "VIREO_EXACT"]
    /// Part of every fast-path verdict key (VireoEngine `FastPath.identity`, the one configuration engines select their
    /// path from and the only way engine code reads these switches): a verdict reached while one is set is stored under a different
    /// key, so it can neither qualify nor disqualify the shipping path. Profiling switches only add timing lines.
    public static func affectsModelPath(_ name: String) -> Bool {
        !name.hasSuffix("_PROFILE") && (modelPath.contains(name) || modelPathPrefixes.contains { name.hasPrefix($0) })
    }
}
