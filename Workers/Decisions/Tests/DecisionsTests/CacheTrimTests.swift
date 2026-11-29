// SPDX-License-Identifier: MIT
import Testing
@testable import DecisionsWorker

/// The trim after each request must be able to fire: MLX keeps the cache at or under its limit, so a threshold equal
/// to the limit would never return the cache (review of the 15 Nov cleanup).
struct CacheTrimTests {
    @Test func trimThresholdSitsBelowTheCacheLimit() {
        #expect(Worker.trimThresholdBytes == 1_024_000_000)
        #expect(Worker.trimThresholdBytes < Worker.cacheLimitBytes)
    }
}
