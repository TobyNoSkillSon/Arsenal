// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import MLXMirage

/// Review of 8 Nov 2026: extreme aspect ratios made the resize and reader buffers grow without bound (a 16,000,000 x 1
/// image passed the megapixel cap; its reader strip and bilinear buffers would have needed many GB).
struct MirageReviewTests {
    @Test func extremeAspectRatiosAreRefused() throws {
        for (w, h) in [(16_000_000, 1), (1, 16_000_000), (65, 1), (1, 65), (6_500, 100)] {
            #expect(throws: MirageError.self) { try MirageRGB.checkShape(width: w, height: h) }
        }
        for (w, h) in [(64, 1), (1, 64), (640, 480), (4_000, 3_000), (1, 1)] {
            try MirageRGB.checkShape(width: w, height: h)
        }
    }

    @Test func readerStripWidthIsCapped() {
        #expect(MirageGrid.readerStripWidth(cropWidth: 600, cropHeight: 60) == 480)
        #expect(MirageGrid.readerStripWidth(cropWidth: 5, cropHeight: 300) == 1)
        #expect(MirageGrid.readerStripWidth(cropWidth: 4_000, cropHeight: 1) == MirageGrid.maxStripWidth)
        #expect(MirageGrid.readerStripWidth(cropWidth: 16_000_000, cropHeight: 1) == MirageGrid.maxStripWidth)
        // A capped strip still splits into a bounded number of windows.
        let windows = MirageGrid.readerWindows(crop: [UInt8](repeating: 0, count: 48 * MirageGrid.maxStripWidth * 3), width: MirageGrid.maxStripWidth)
        #expect(windows.count == 37)
    }

    @Test func readerWindowsRunInBoundedChunks() {
        #expect(MiragePipeline.chunks(0).isEmpty)
        #expect(MiragePipeline.chunks(1) == [0..<1])
        #expect(MiragePipeline.chunks(8) == [0..<8])
        #expect(MiragePipeline.chunks(37) == [0..<8, 8..<16, 16..<24, 24..<32, 32..<37])
        #expect(MiragePipeline.chunks(37).allSatisfy { $0.count <= MiragePipeline.readerChunk })
    }

    @Test func unloadedModelDeclaresNoMemory() {
        #expect(NativeMirage().peakBytes == 0)
        #expect(NativeMirage.activationAllowance > 0)
    }
}
