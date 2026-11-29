import Foundation

/// Vella's kept levers. Arsenal selects them explicitly per model (`KeptLevers(enabled:)`).
public struct KeptLevers: Equatable, Sendable {
    public static let switches = ["VELLA_PARAKEET_INT8", "VELLA_PARAKEET_INT4", "VELLA_PARAKEET_TAILBLOCK",
                                 "VELLA_NEMO_KEEPCACHE", "VELLA_NEMO_JOINTBATCH"]
    public let enabled: Set<String>
    public func contains(_ name: String) -> Bool { enabled.contains(name) }
    /// An explicit lever set (Arsenal picks the levers Vella ships for the model instead of reading Vella's environment).
    public init(enabled: Set<String>) { self.enabled = enabled.intersection(Self.switches) }
}
