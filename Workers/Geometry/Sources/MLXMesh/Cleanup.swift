// swiftlint:disable all
// Vendored inference/geometry source; see PORTED-FROM.md.
import Foundation
import MLX

extension Mesh {
    /// Return a new mesh keeping only faces where `mask[i]` is true. Vertices
    /// no longer referenced by any kept face are dropped and face indices are
    /// remapped to the dense `[0..<V')` range. CPU pass for now.
    public func selectingFaces(_ mask: MLXArray) -> Mesh {
        precondition(mask.dim(0) == faceCount, "mask must have length F=\(faceCount), got \(mask.dim(0))")
        let keep = mask.asArray(Bool.self)
        let f = faces.asArray(Int32.self)
        let v = vertices.asArray(Float.self)

        // Walk faces, collect kept indices and the set of referenced vertices.
        var referenced = Array(repeating: false, count: vertexCount)
        var keptFaces: [Int] = []
        keptFaces.reserveCapacity(faceCount)
        for i in 0..<faceCount where keep[i] {
            keptFaces.append(i)
            referenced[Int(f[i * 3 + 0])] = true
            referenced[Int(f[i * 3 + 1])] = true
            referenced[Int(f[i * 3 + 2])] = true
        }

        // Dense remap old vertex idx → new.
        var remap = Array(repeating: Int32(-1), count: vertexCount)
        var newVerts: [Float] = []
        newVerts.reserveCapacity(vertexCount * 3)
        var nextNewIdx: Int32 = 0
        for oldIdx in 0..<vertexCount where referenced[oldIdx] {
            remap[oldIdx] = nextNewIdx
            newVerts.append(v[oldIdx * 3 + 0])
            newVerts.append(v[oldIdx * 3 + 1])
            newVerts.append(v[oldIdx * 3 + 2])
            nextNewIdx += 1
        }

        var newFaces: [Int32] = []
        newFaces.reserveCapacity(keptFaces.count * 3)
        for i in keptFaces {
            newFaces.append(remap[Int(f[i * 3 + 0])])
            newFaces.append(remap[Int(f[i * 3 + 1])])
            newFaces.append(remap[Int(f[i * 3 + 2])])
        }

        let newV =
            newVerts.isEmpty
            ? MLXArray([] as [Float], [0, 3])
            : MLXArray(newVerts, [newVerts.count / 3, 3])
        let newF =
            newFaces.isEmpty
            ? MLXArray([] as [Int32], [0, 3])
            : MLXArray(newFaces, [newFaces.count / 3, 3])
        return Mesh(vertices: newV, faces: newF)
    }

    /// Propagate face winding consistency across each connected component.
    ///
    /// Two adjacent triangles agree on winding iff their shared edge appears
    /// in opposite directions in their respective windings. We DFS from one
    /// face per component, flipping neighbours that disagree. The seed face's
    /// orientation is taken as-is (we don't choose outward vs inward — match
    /// CuMesh, which does the same).
    public func unifyFaceOrientations() -> Mesh {
        let table = edgeTable()
        let f = faces.asArray(Int32.self)
        let edges = table.edges.asArray(Int32.self)
        let stride = UInt64(vertexCount) + 1

        // canonical-key → edge-table index
        var edgeIndex = [UInt64: Int](minimumCapacity: table.count)
        for i in 0..<table.count {
            let lo = UInt64(UInt32(bitPattern: edges[i * 2]))
            let hi = UInt64(UInt32(bitPattern: edges[i * 2 + 1]))
            edgeIndex[lo * stride + hi] = i
        }

        // For each face, its 3 contributed (edge_idx, sign) pairs.
        // sign = +1 if face traverses lo→hi on this edge, -1 if hi→lo.
        var faceEdges = Array(
            repeating: Array(repeating: (idx: 0, sign: Int8(0)), count: 3),
            count: faceCount
        )
        // For each edge in the table, list of incident (face, sign).
        var edgeFaces = Array(repeating: [(face: Int, sign: Int8)](), count: table.count)

        for fi in 0..<faceCount {
            for k in 0..<3 {
                let a = UInt32(bitPattern: f[fi * 3 + k])
                let b = UInt32(bitPattern: f[fi * 3 + (k + 1) % 3])
                let sign: Int8 = a < b ? 1 : -1
                let lo = min(a, b), hi = max(a, b)
                let key = UInt64(lo) * stride + UInt64(hi)
                let eIdx = edgeIndex[key]!
                faceEdges[fi][k] = (eIdx, sign)
                edgeFaces[eIdx].append((fi, sign))
            }
        }

        // DFS from each unvisited face. flip[fi] = true means reverse winding.
        var flip = [Bool](repeating: false, count: faceCount)
        var visited = [Bool](repeating: false, count: faceCount)
        var stack: [Int] = []
        for seed in 0..<faceCount where !visited[seed] {
            visited[seed] = true
            stack.append(seed)
            while let cur = stack.popLast() {
                let curFlipFactor: Int8 = flip[cur] ? -1 : 1
                for (eIdx, curOrigSign) in faceEdges[cur] {
                    let curEffective = curOrigSign * curFlipFactor
                    for (neighbour, nOrigSign) in edgeFaces[eIdx] where neighbour != cur && !visited[neighbour] {
                        visited[neighbour] = true
                        // Want neighbour's effective sign to be opposite of cur's.
                        // neighbourEffective = nOrigSign * (flip[neighbour] ? -1 : 1)
                        // Solve for flip[neighbour]:
                        flip[neighbour] = (nOrigSign == curEffective)
                        stack.append(neighbour)
                    }
                }
            }
        }

        // Apply flips by swapping the last two indices of each flipped face.
        var newFaces = f
        for fi in 0..<faceCount where flip[fi] {
            newFaces.swapAt(fi * 3 + 1, fi * 3 + 2)
        }
        return Mesh(
            vertices: vertices,
            faces: MLXArray(newFaces, [faceCount, 3])
        )
    }
}

// swiftlint:enable all
