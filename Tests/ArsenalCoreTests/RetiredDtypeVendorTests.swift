// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore

/// Derived int8 tiers stay retired; a maker's own published int8 (Bielik's MLX 8-bit) stays servable.
/// The installed app refused Bielik's int8 with "int8 is no longer offered" before this distinction (8 Nov 2026).
struct RetiredDtypeVendorTests {
    private var repo: URL { URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent() }
    private func manifest(_ id: String) throws -> ModelManifest {
        try ModelManifest.load(repo.appendingPathComponent("models/\(id)"), kindsDirectory: repo.appendingPathComponent("Resources/kinds"))
    }

    @Test func vendorInt8IsServableAndDerivedInt8StaysRetired() throws {
        let bielik = try manifest("bielik-11b-v3.0-instruct")
        #expect(bielik.formats.first { $0.id == "int8" }?.source == .vendor)
        #expect(!RetiredDtype.isRetired("int8", in: bielik))
        #expect(!RetiredDtype.isRetired("int4", in: bielik))

        let flux = try manifest("flux2-klein-4b")
        if let int8 = flux.formats.first(where: { $0.id == "int8" }) { #expect(int8.source != .vendor) }
        #expect(RetiredDtype.isRetired("int8", in: flux))
        #expect(RetiredDtype.isRetired("int8"))
    }
}
