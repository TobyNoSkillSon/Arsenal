// SPDX-License-Identifier: MIT
import Foundation

/// Sources are never retired; older builds removed a 16-bit copy after a verified derived load and left a receipt,
/// which the row still explains.
enum SourceRetentionPolicy {}

extension SourceRetentionPolicy {
    /// The row note for a removed 16-bit copy. When the current Get plan needs a download, it says so and how much;
    /// every tier still to be made needs that copy too (a quantized tier is never re-quantized from another).
    static func rowNote(_ receipt: SourceRetentionReceipt, downloadBytes: Int64?) -> String {
        guard let bytes = downloadBytes, bytes > 0 else { return receipt.note }
        return "16-bit copy removed while \(receipt.derivedPrecision) was in use; Get of \(receipt.sourcePrecision) or another tier downloads it again (\(size(bytes)))"
    }
    static func size(_ bytes: Int64) -> String {
        if bytes >= 1_000_000_000 { return String(format: "%.1f GB", Double(bytes) / 1e9) }
        if bytes >= 1_000_000 { return String(format: "%.0f MB", Double(bytes) / 1e6) }
        return "\(bytes) bytes"
    }
}

extension PrecisionState {
    /// Phase of a not-installed 16-bit tier that source retention removed; the row's retentionNote explains it.
    public static let sourceRemovedPhase = "sourceRemoved"
}
