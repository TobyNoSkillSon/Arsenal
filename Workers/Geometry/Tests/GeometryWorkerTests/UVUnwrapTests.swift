// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXMesh
import Testing

/// xatlas calls the Swift cancellation box back through an unretained pointer for the whole generate call; the box must
/// stay alive until the call returns (UVUnwrap.swift keeps it with `withExtendedLifetime`). CPU only: xatlas runs on the
/// CPU and the mesh arrays are evaluated on the CPU device.
struct UVUnwrapTests {
    /// A closed octahedron: 6 vertices, 8 faces.
    static func octahedron() -> Mesh {
        let vertices: [Float] = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]
        let faces: [Int32] = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5]
        return Mesh(vertices: MLXArray(vertices, [6, 3]), faces: MLXArray(faces, [8, 3]))
    }

    @Test func unwrapCallsTheCancellationBoxAndFinishes() throws {
        NativeRuntime.prepare()
        try Device.withDefaultDevice(.cpu) {
            let calls = Counter()
            let result = try Self.octahedron().uvUnwrap(resolution: 64) {
                calls.add()
                return false
            }
            #expect(result.mesh.faceCount == 8)
            #expect(result.uvs.dim(1) == 2 && result.uvs.dim(0) == result.mesh.vertexCount)
            #expect(!result.charts.isEmpty)
            #expect(calls.value > 0, "xatlas never called the cancellation box")
        }
    }

    @Test func cancellationThroughTheBoxStopsTheUnwrap() {
        NativeRuntime.prepare()
        _ = Device.withDefaultDevice(.cpu) {
            #expect(throws: (any Error).self) { try Self.octahedron().uvUnwrap(resolution: 64) { true } }
        }
    }
}

private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    func add() { lock.withLock { count += 1 } }
}
