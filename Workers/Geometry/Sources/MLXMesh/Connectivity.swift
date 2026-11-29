// swiftlint:disable all
// Vendored inference/geometry source; see PORTED-FROM.md.
import Foundation
import MLX

/// Undirected edges of a triangle mesh, deduplicated and annotated with
/// face-incidence counts.
public struct EdgeTable {
    /// `[E, 2]` int32 — each row `(lo, hi)` with `lo < hi`, sorted ascending by key.
    public let edges: MLXArray
    /// `[E]` int32 — number of faces incident to each edge.
    /// `1` → boundary, `2` → manifold interior, `≥3` → non-manifold.
    public let edgeFaceCount: MLXArray

    public var count: Int { edges.dim(0) }

    /// Boolean mask `[E]` selecting boundary edges (incidence == 1).
    public var boundaryMask: MLXArray { edgeFaceCount .== MLXArray(Int32(1)) }
    /// Boolean mask `[E]` selecting non-manifold edges (incidence > 2).
    public var nonManifoldMask: MLXArray { edgeFaceCount .> MLXArray(Int32(2)) }
}

extension Mesh {
    /// Build the undirected edge table. Pulls `faces` to the CPU and performs the
    /// canonicalize/sort/dedupe pass in Swift.
    public func edgeTable() -> EdgeTable {
        let f = faces.asArray(Int32.self)
        let fcount = faceCount
        let stride = UInt64(vertexCount) + 1 // separator for packing (lo, hi) → key

        var keys: [UInt64] = []
        keys.reserveCapacity(fcount * 3)
        for fi in 0..<fcount {
            let i0 = UInt64(UInt32(bitPattern: f[fi * 3 + 0]))
            let i1 = UInt64(UInt32(bitPattern: f[fi * 3 + 1]))
            let i2 = UInt64(UInt32(bitPattern: f[fi * 3 + 2]))
            for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                let lo = min(a, b), hi = max(a, b)
                keys.append(lo * stride + hi)
            }
        }
        keys.sort()

        var edgesFlat: [Int32] = []
        var counts: [Int32] = []
        var i = 0
        while i < keys.count {
            var j = i + 1
            while j < keys.count && keys[j] == keys[i] { j += 1 }
            let lo = Int32(keys[i] / stride)
            let hi = Int32(keys[i] % stride)
            edgesFlat.append(lo)
            edgesFlat.append(hi)
            counts.append(Int32(j - i))
            i = j
        }
        let e = counts.count
        return EdgeTable(
            edges: MLXArray(edgesFlat, [e, 2]),
            edgeFaceCount: MLXArray(counts, [e])
        )
    }

    /// Dense connected-component IDs per vertex, `[V]` int32, values in `0..<K`.
    /// Isolated vertices (no incident edge) get their own component. CPU union-find.
    public func connectedComponents(edgeTable: EdgeTable? = nil) -> MLXArray {
        let table = edgeTable ?? self.edgeTable()
        let edges = table.edges.asArray(Int32.self)
        let V = vertexCount

        var parent = Array(0..<V)
        var rank = Array(repeating: 0, count: V)

        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            // path compression
            var c = x
            while parent[c] != r {
                let next = parent[c]
                parent[c] = r
                c = next
            }
            return r
        }

        func union(_ a: Int, _ b: Int) {
            let ra = find(a), rb = find(b)
            if ra == rb { return }
            if rank[ra] < rank[rb] {
                parent[ra] = rb
            } else if rank[ra] > rank[rb] {
                parent[rb] = ra
            } else {
                parent[rb] = ra
                rank[ra] += 1
            }
        }

        for i in stride(from: 0, to: edges.count, by: 2) {
            union(Int(edges[i]), Int(edges[i + 1]))
        }

        // Densify: map each root to a dense [0..K) id in first-seen order.
        var rootToDense: [Int: Int32] = [:]
        var labels = [Int32](repeating: 0, count: V)
        var next: Int32 = 0
        for v in 0..<V {
            let r = find(v)
            if let id = rootToDense[r] {
                labels[v] = id
            } else {
                rootToDense[r] = next
                labels[v] = next
                next += 1
            }
        }
        return MLXArray(labels, [V])
    }

    /// Number of connected components, derived from `connectedComponents()`.
    public func componentCount(edgeTable: EdgeTable? = nil) -> Int {
        let labels = connectedComponents(edgeTable: edgeTable).asArray(Int32.self)
        return Int((labels.max() ?? -1) + 1)
    }
}

/// Per-vertex 1-ring (incident neighbors) in CSR layout.
/// Neighbors of vertex `v` are `neighbors[offsets[v]..<offsets[v+1]]`.
public struct VertexAdjacency {
    /// `[2E]` int32 — each undirected edge contributes both endpoints.
    public let neighbors: MLXArray
    /// `[V + 1]` int32 — prefix offsets into `neighbors`.
    public let offsets: MLXArray

    public var vertexCount: Int { offsets.dim(0) - 1 }
}

extension Mesh {
    /// Build per-vertex 1-ring adjacency from the edge table.
    public func vertexAdjacency(edgeTable: EdgeTable? = nil) -> VertexAdjacency {
        let table = edgeTable ?? self.edgeTable()
        let edges = table.edges.asArray(Int32.self)
        let E = table.count
        let V = vertexCount

        // Per-vertex degree.
        var counts = [Int](repeating: 0, count: V)
        for i in 0..<E {
            counts[Int(edges[i * 2])] += 1
            counts[Int(edges[i * 2 + 1])] += 1
        }

        // Prefix-sum to offsets.
        var offsets = [Int32](repeating: 0, count: V + 1)
        for v in 0..<V {
            offsets[v + 1] = offsets[v] + Int32(counts[v])
        }

        // Scatter neighbours using a moving cursor per vertex.
        var cursors = (0..<V).map { Int(offsets[$0]) }
        var neighbors = [Int32](repeating: 0, count: 2 * E)
        for i in 0..<E {
            let a = Int(edges[i * 2])
            let b = Int(edges[i * 2 + 1])
            neighbors[cursors[a]] = Int32(b); cursors[a] += 1
            neighbors[cursors[b]] = Int32(a); cursors[b] += 1
        }

        let neighArr =
            neighbors.isEmpty
            ? MLXArray([] as [Int32], [0])
            : MLXArray(neighbors, [neighbors.count])
        return VertexAdjacency(
            neighbors: neighArr,
            offsets: MLXArray(offsets, [offsets.count])
        )
    }
}

/// Per-vertex incident-edge list in CSR layout. Built from an existing edge
/// table; the edges referenced are indices into that table's rows.
public struct VertexEdgeAdjacency {
    /// `[2E]` int32 — edge indices, packed CSR per vertex.
    public let edgeIndices: MLXArray
    /// `[V + 1]` int32 — start offsets into `edgeIndices`.
    public let offsets: MLXArray

    public var vertexCount: Int { offsets.dim(0) - 1 }
}

extension Mesh {
    /// CSR adjacency mapping each vertex to the edges (in `edgeTable`) it
    /// participates in. Built by degree-histogram + cursor-scatter, just like
    /// `vertexAdjacency()`.
    public func vertexEdgeAdjacency(edgeTable: EdgeTable? = nil) -> VertexEdgeAdjacency {
        let table = edgeTable ?? self.edgeTable()
        let edges = table.edges.asArray(Int32.self)
        let E = table.count
        let V = vertexCount

        var counts = [Int](repeating: 0, count: V)
        for i in 0..<E {
            counts[Int(edges[i * 2])] += 1
            counts[Int(edges[i * 2 + 1])] += 1
        }
        var offsets = [Int32](repeating: 0, count: V + 1)
        for v in 0..<V {
            offsets[v + 1] = offsets[v] + Int32(counts[v])
        }

        var cursors = (0..<V).map { Int(offsets[$0]) }
        var edgeIdx = [Int32](repeating: 0, count: 2 * E)
        for i in 0..<E {
            let a = Int(edges[i * 2])
            let b = Int(edges[i * 2 + 1])
            edgeIdx[cursors[a]] = Int32(i); cursors[a] += 1
            edgeIdx[cursors[b]] = Int32(i); cursors[b] += 1
        }

        let arr =
            edgeIdx.isEmpty
            ? MLXArray([] as [Int32], [0])
            : MLXArray(edgeIdx, [edgeIdx.count])
        return VertexEdgeAdjacency(
            edgeIndices: arr,
            offsets: MLXArray(offsets, [offsets.count])
        )
    }
}

// swiftlint:enable all
