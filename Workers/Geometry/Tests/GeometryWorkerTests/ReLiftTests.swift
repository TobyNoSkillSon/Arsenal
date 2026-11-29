// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import IntegrationKit
import MLX
import MLXNN
import ArsenalWire
import Testing
@testable import GeometryWorker
@testable import MLXReLift

/// ReLift without weights or inference: checkpoint layouts, the lift and corrector inputs against the makers' code
/// (CPU float32 fixtures from Workers/Geometry/scripts/relift_fixture.py), windows, padding, grouping, requests and video orientation.
@Suite struct ReLiftTests {
    static func shapes(_ module: Module) -> [String: [Int]] {
        Dictionary(uniqueKeysWithValues: module.parameters().flattened().map { ($0.0, $0.1.shape) })
    }

    @Test func trackerCheckpointMapsOntoTheGraph() {
        NativeRuntime.prepare()
        #expect(ReLiftFixture.tracker.count == ReLiftWeights.trackerTensorCount)
        var mapped: [String: [Int]] = [:]
        for (key, shape) in ReLiftFixture.tracker {
            guard let name = ReLiftWeights.trackerName(key) else { Issue.record("unmapped \(key)"); continue }
            #expect(mapped.updateValue(ReLiftWeights.trackerShape(name, shape), forKey: name) == nil, "duplicate \(name)")
        }
        let graph = Self.shapes(AllTrackerNetwork(.released))
        #expect(
            Set(mapped.keys) == Set(graph.keys),
            "missing \(Set(graph.keys).subtracting(mapped.keys).sorted().prefix(4)), extra \(Set(mapped.keys).subtracting(graph.keys).sorted().prefix(4))")
        for (name, shape) in mapped { #expect(graph[name] == shape, "\(name): \(shape) vs \(graph[name] ?? [])") }
        #expect(ReLiftFixture.tracker.values.reduce(0) { $0 + $1.reduce(1, *) } == 16_479_010)
    }

    @Test func correctorCheckpointMapsOntoTheGraph() {
        NativeRuntime.prepare()
        #expect(ReLiftFixture.corrector.count == ReLiftWeights.correctorTensorCount)
        var mapped: [String: [Int]] = [:]
        for (key, shape) in ReLiftFixture.corrector {
            guard let name = ReLiftWeights.correctorName(key) else { Issue.record("unmapped \(key)"); continue }
            #expect(mapped.updateValue(shape, forKey: name) == nil, "duplicate \(name)")
        }
        let graph = Self.shapes(ReLiftCorrector(.released))
        #expect(Set(mapped.keys) == Set(graph.keys))
        for (name, shape) in mapped { #expect(graph[name] == shape, "\(name)") }
        #expect(ReLiftFixture.corrector.values.reduce(0) { $0 + $1.reduce(1, *) } == 19_145_100)
    }

    @Test func namesOutsideTheReleasedGraphAreRefused() {
        #expect(ReLiftWeights.trackerName("fnet.conv1.weight") == nil)
        #expect(ReLiftWeights.trackerName("cnn.features.6.0.weight") == nil)
        #expect(ReLiftWeights.trackerName("update_block.refine.0.block.attn.to_v.weight") == nil)
        #expect(ReLiftWeights.correctorName("blocks.0.mlp.1.weight") == nil)
        #expect(ReLiftWeights.trackerName("cnn.features.4.1.weight") == "encoder.downs.1.conv.weight")
        #expect(ReLiftWeights.trackerName("update_block.refine.3.block.5.bias") == "update_block.space.1.fc2.bias")
        #expect(ReLiftWeights.trackerShape("x.layer_scale", [128, 1]) == [128])
        #expect(ReLiftWeights.trackerShape("x.weight", [256, 2, 5, 5]) == [256, 5, 5, 2])
    }

    static func close(_ a: [Float], _ b: [Float], _ tol: Float = 2e-5) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= tol * Swift.max(1, abs($1)) }
    }

    @Test func liftMatchesBuildRays() {
        let s = ReLiftFixture.liftShape, n = s.h * s.w
        // fixture tracks are (T, H, W, 2); the lift takes (T, N, 2) with N = H * W in row order: the same layout
        let k = (0..<s.t).map { Array(ReLiftFixture.liftIntrinsics[($0 * 9)..<($0 * 9 + 9)]) }
        let p = (0..<s.t).map { Array(ReLiftFixture.liftPoses[($0 * 16)..<($0 * 16 + 16)]) }
        let rays = ReLiftLift.rays(tracks: ReLiftFixture.liftTracks, count: n, depth: ReLiftFixture.liftDepth, height: s.h, width: s.w, intrinsics: k, poses: p)
        #expect(Self.close(rays.origin, ReLiftFixture.liftOrigin))
        #expect(Self.close(rays.direction, ReLiftFixture.liftDirection))
        #expect(Self.close(rays.distance, ReLiftFixture.liftDistance))
    }

    @Test func featuresMatchInterpInitAndFeaturesClean() {
        let s = ReLiftFixture.featShape
        let origin = (0..<s.t).map { Array(ReLiftFixture.featOrigin[($0 * 3)..<($0 * 3 + 3)]) }
        for track in 0..<s.p {
            func column(_ values: [Float], _ c: Int) -> [Float] { (0..<s.t).flatMap { t in values[((t * s.p + track) * c)..<((t * s.p + track) * c + c)] } }
            let observed = (0..<s.t).map { ReLiftFixture.featObserved[$0 * s.p + track] }
            let out = ReLiftLift.features(y: column(ReLiftFixture.featY, 3), ray: column(ReLiftFixture.featRay, 3), observed: observed, origin: origin)
            #expect(Self.close(out.features, column(ReLiftFixture.featFeatures, 14)), "track \(track)")
            #expect(Self.close(out.start, column(ReLiftFixture.featStart, 3)), "track \(track)")
            #expect(Self.close(out.anchor, Array(ReLiftFixture.featAnchor[(track * 3)..<(track * 3 + 3)])))
        }
    }

    @Test func scaleIsTheLowerMedianOfValidDepths() {
        #expect(ReLiftLift.scale(referenceDepth: [4, 0, 1, 3, 2, -1, .nan]) == 2)
        #expect(ReLiftLift.scale(referenceDepth: [0, 0]) == 1)
    }

    @Test func passesFillTheLastGroupByRepeatingItsTracks() {
        let passes = ReLiftLift.passes(Array(0..<2500), group: 1024, batch: 8)
        #expect(passes.count == 1 && passes[0].count == 3 && passes[0].allSatisfy { $0.count == 1024 })
        #expect(Array(passes[0][2][452..<456]) == [0, 1, 2, 3])
        let two = ReLiftLift.passes(Array(0..<9000), group: 1024, batch: 8)
        #expect(two.map(\.count) == [8, 1])
        #expect(Set(two.flatMap { $0.flatMap { $0 } }) == Set(0..<9000))
        let order = ReLiftLift.shuffled(Array(0..<1000))
        #expect(order.sorted() == Array(0..<1000) && order != Array(0..<1000) && order == ReLiftLift.shuffled(Array(0..<1000)))
    }

    @Test func windowsAndPaddingFollowAllTracker() {
        #expect(AllTrackerNetwork.windows(frames: 24, window: 16) == ([0, 8], 24))
        #expect(AllTrackerNetwork.windows(frames: 48, window: 16) == ([0, 8, 16, 24, 32], 48))
        #expect(AllTrackerNetwork.windows(frames: 17, window: 16) == ([0, 8], 24))
        #expect(AllTrackerNetwork.windows(frames: 5, window: 16) == ([0], 16))
        #expect(AllTrackerNetwork.padding(height: 232, width: 256) == (12, 12, 0, 0))
        #expect(AllTrackerNetwork.padding(height: 280, width: 504) == (20, 20, 4, 4))
    }

    @Test func areaPoolingBinsOverlapWhenSizesDoNotDivide() {
        // adaptive_avg_pool 5 -> 2: [0, 3) and [2, 5)
        let w = AllTrackerCorrelation.poolingWeights(output: 2, input: 5)
        let third: Float = 1.0 / 3.0
        let expected: [Float] = [third, third, third, 0, 0, 0, 0, third, third, third]
        #expect(Self.close(w, expected))
        #expect(Self.close(AllTrackerCorrelation.poolingWeights(output: 2, input: 4), [0.5, 0.5, 0, 0, 0, 0, 0.5, 0.5]))
    }

    @Test func requestDefaultsAndBounds() throws {
        let r = try ReLiftAdapter.request(["video": ["path": "/v.mp4"]])
        #expect(r.frames == 48 && r.start == 0 && r.step == 1)
        #expect(r.maxPoints == 4096 && r.preview)
        #expect(r.points == nil && r.gridStep == nil)
        for bad: JSONObject in [
            [:], ["video": ["path": "/v.mp4"], "max_frames": 85], ["video": ["path": "/v.mp4"], "max_frames": 2],
            ["video": ["path": "/v.mp4"], "points": [["x": 1.5, "y": 0]]],
            ["video": ["path": "/v.mp4"], "points": [["x": 0.5, "y": 0.5]], "grid_step": 4], ["video": ["path": "/v.mp4"], "max_points": 1.5]
        ] {
            #expect(throws: WorkerFailure.self) { try ReLiftAdapter.request(bad) }
        }
    }

    @Test func queriesFitTheBudget() throws {
        var r = try ReLiftAdapter.request(["video": ["path": "/v.mp4"], "max_points": 100])
        let q = ReLiftAdapter.queries(r, width: 504, height: 280, frames: 48)
        #expect(q.count <= 100 && q.count > 50)
        r.gridStep = 1; r.maxPoints = 65536
        let dense = ReLiftAdapter.queries(r, width: 504, height: 280, frames: 84)
        #expect(dense.count * (ReLiftAdapter.bytesPerCell * 84 + 8) <= ReLiftAdapter.outputBudget)
        r = try ReLiftAdapter.request(["video": ["path": "/v.mp4"], "points": [["x": 0, "y": 0], ["x": 1, "y": 1], ["x": 0.0001, "y": 0]]])
        #expect(ReLiftAdapter.queries(r, width: 10, height: 8, frames: 3) == [0, 79])
    }

    @Test func rotationsAreQuarterTurns() {
        #expect(ReLiftMedia.quarterTurns(.identity) == 0)
        #expect(ReLiftMedia.quarterTurns(CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: 1080, ty: 0)) == 1)
        #expect(ReLiftMedia.quarterTurns(CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: 0, ty: 0)) == nil)
        // 2 x 1 image, pixels A then B; a clockwise turn puts A on top of a 1 x 2 column
        let rgb: [UInt8] = [1, 1, 1, 2, 2, 2]
        let turned = ReLiftMedia.rotate(rgb, width: 2, height: 1, turns: 1)
        #expect(turned.width == 1 && turned.height == 2 && turned.rgb == [1, 1, 1, 2, 2, 2])
        let back = ReLiftMedia.rotate(rgb, width: 2, height: 1, turns: 3)
        #expect(back.rgb == [2, 2, 2, 1, 1, 1])
        #expect(ReLiftMedia.rotate(rgb, width: 2, height: 1, turns: 2).rgb == [2, 2, 2, 1, 1, 1])
    }

    @Test func geometryWindowsAllStartWithTheFirstFrame() {
        #expect(ReLiftGeometry.windows(frames: 20, window: 32) == [Array(0..<20)])
        #expect(ReLiftGeometry.windows(frames: 48, window: 32) == [Array(0..<32), [0] + Array(32..<48)])
        #expect(ReLiftGeometry.windows(frames: 84, window: 32) == [Array(0..<32), [0] + Array(32..<63), [0] + Array(63..<84)])
        #expect(ReLiftGeometry.windows(frames: 32, window: 32).count == 1)
    }

    @Test func rigidInverseUndoesAPose() {
        let a = 0.3
        let m: [Double] = [cos(a), -sin(a), 0, 1.5, sin(a), cos(a), 0, -0.25, 0, 0, 1, 2, 0, 0, 0, 1]
        let identity = ReLiftGeometry.multiply(ReLiftGeometry.rigidInverse(m), m)
        for (i, v) in identity.enumerated() { #expect(abs(v - (i % 5 == 0 ? 1 : 0)) < 1e-12) }
        #expect(ReLiftGeometry.median([3, -1, 1, 2, .nan, 0]) == 2)
    }

    @Test func adapterDeclaresItsOperationAndRecipe() {
        let adapter = ReLiftAdapter()
        #expect(adapter.operations == ["track_points_3d"] && adapter.architecture == "relift")
        #expect(ReLiftAdapter.conversion.recipe == "cast:geometry-relift-v1")
    }
}
