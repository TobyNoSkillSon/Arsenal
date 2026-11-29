// SPDX-License-Identifier: MIT
import Foundation

/// CoLa3D's standard segmentation post-process (`segment_postprocess.postprocess_segmentation`), on the host:
/// sigmoid → multi-hot at the threshold → query NMS by IoU → tiny-query removal → fallback assignment → primary labels →
/// fragment suppression by 6-connected components → compaction to the active parts.
public enum SceneSegmentation {
    public struct Result: Equatable {
        public var multihot: [[Bool]] // [part][voxel]
        public var primary: [Int] // [voxel] → part
        public var parts: Int { multihot.count }
    }

    static let offsets6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    static func argmax(_ row: ArraySlice<Float>) -> Int {
        var best = row.startIndex, value = -Float.infinity
        for i in row.indices where row[i] > value { value = row[i]; best = i }
        return best - row.startIndex
    }

    /// logits [n*q] row-major (voxel, query); coords [n*3].
    public static func standard(
        logits: [Float], queries q: Int, coords: [Int32], assignThreshold: Float = 0.5, nmsIoU: Float = 0.5,
        fragmentMinVoxels: Int = 5, fragmentRatio: Float = 0.05, maxRefineIterations: Int = 2, minObjectVoxels: Int = 20
    ) -> Result {
        let n = coords.count / 3
        // torch.sigmoid in float32
        let probs = logits.map { 1 / (1 + Foundation.exp(-$0)) }
        var mh = [[Bool]](repeating: [Bool](repeating: false, count: n), count: q)
        for i in 0..<n {
            var any = false
            for j in 0..<q where probs[i * q + j] > assignThreshold { mh[j][i] = true; any = true }
            if !any { mh[argmax(probs[(i * q)..<(i * q + q)])][i] = true }
        }
        // query NMS: scores = sum of probs over assigned voxels, merge into a kept query when IoU > threshold
        var scores = [Float](repeating: 0, count: q)
        for j in 0..<q { for i in 0..<n where mh[j][i] { scores[j] += probs[i * q + j] } }
        let order = (0..<q).sorted { scores[$0] > scores[$1] || (scores[$0] == scores[$1] && $0 < $1) }
        var keep: [Int] = []
        for j in order {
            guard mh[j].contains(true) else { continue }
            var merged = false
            for k in keep {
                var inter = 0, union = 0
                for i in 0..<n { if mh[j][i] && mh[k][i] { inter += 1 }; if mh[j][i] || mh[k][i] { union += 1 } }
                guard union > 0 else { continue }
                if Float(inter) / Float(union) > nmsIoU {
                    for i in 0..<n where mh[j][i] { mh[k][i] = true }
                    mh[j] = [Bool](repeating: false, count: n)
                    merged = true; break
                }
            }
            if !merged { keep.append(j) }
        }
        // tiny queries: drop, give orphaned voxels to their best non-tiny query
        let sizes = (0..<q).map { j in mh[j].reduce(0) { $0 + ($1 ? 1 : 0) } }
        let tiny = sizes.map { $0 < minObjectVoxels }
        for j in 0..<q where tiny[j] {
            let voxels = mh[j]
            mh[j] = [Bool](repeating: false, count: n)
            for i in 0..<n where voxels[i] && !(0..<q).contains(where: { mh[$0][i] }) {
                var best = 0, value = -Float.infinity
                for k in 0..<q { let p = tiny[k] ? -1 : probs[i * q + k]; if p > value { value = p; best = k } }
                mh[best][i] = true
            }
        }
        for i in 0..<n where !(0..<q).contains(where: { mh[$0][i] }) { mh[argmax(probs[(i * q)..<(i * q + q)])][i] = true }
        var primary = [Int](repeating: 0, count: n)
        for i in 0..<n {
            var best = 0, value = -Float.infinity
            for j in 0..<q { let p = mh[j][i] ? probs[i * q + j] : -1; if p > value { value = p; best = j } }
            primary[i] = best
        }
        suppressFragments(&mh, &primary, coords: coords, fragmentMinVoxels: fragmentMinVoxels, fragmentRatio: fragmentRatio, iterations: maxRefineIterations)
        // compaction
        let active = (0..<q).filter { mh[$0].contains(true) }
        guard !active.isEmpty else { return Result(multihot: [[Bool](repeating: true, count: n)], primary: [Int](repeating: 0, count: n)) }
        var toPart = [Int](repeating: -1, count: q)
        for (k, j) in active.enumerated() { toPart[j] = k }
        return Result(multihot: active.map { mh[$0] }, primary: primary.map { Swift.max(toPart[$0], 0) })
    }

    static func key(_ x: Int, _ y: Int, _ z: Int) -> Int64 { Int64(x + 1) << 40 | Int64(y + 1) << 20 | Int64(z + 1) }

    /// Components of a voxel subset, in the maker's BFS order (start voxels by index, 6-neighbours in `offsets6` order).
    static func components(_ indices: [Int], coords: [Int32]) -> [[Int]] {
        var local = [Int64: Int](minimumCapacity: indices.count)
        for (l, g) in indices.enumerated() { local[key(Int(coords[3 * g]), Int(coords[3 * g + 1]), Int(coords[3 * g + 2]))] = l }
        var visited = [Bool](repeating: false, count: indices.count), out: [[Int]] = []
        for s in indices.indices where !visited[s] {
            var comp: [Int] = [], queue = [s], head = 0
            visited[s] = true
            while head < queue.count {
                let l = queue[head]; head += 1; comp.append(l)
                let g = indices[l], x = Int(coords[3 * g]), y = Int(coords[3 * g + 1]), z = Int(coords[3 * g + 2])
                for o in offsets6 {
                    if let nb = local[key(x + o.0, y + o.1, z + o.2)], !visited[nb] { visited[nb] = true; queue.append(nb) }
                }
            }
            out.append(comp)
        }
        return out
    }

    static func suppressFragments(_ mh: inout [[Bool]], _ primary: inout [Int], coords: [Int32], fragmentMinVoxels: Int, fragmentRatio: Float, iterations: Int) {
        let n = primary.count
        var global = [Int64: Int](minimumCapacity: n)
        for i in 0..<n { global[key(Int(coords[3 * i]), Int(coords[3 * i + 1]), Int(coords[3 * i + 2]))] = i }
        for _ in 0..<iterations {
            var changed = false
            for label in Array(Set(primary)).sorted() { // torch.unique: sorted
                let indices = (0..<n).filter { primary[$0] == label }
                guard !indices.isEmpty else { continue }
                let comps = components(indices, coords: coords)
                guard comps.count > 1 else { continue }
                var largest = 0
                for c in comps.indices where comps[c].count > comps[largest].count { largest = c }
                for (c, comp) in comps.enumerated() where c != largest {
                    guard comp.count < fragmentMinVoxels || Float(comp.count) < fragmentRatio * Float(indices.count) else { continue }
                    for l in comp {
                        let g = indices[l], x = Int(coords[3 * g]), y = Int(coords[3 * g + 1]), z = Int(coords[3 * g + 2])
                        var votes: [Int] = []
                        for o in offsets6 {
                            if let nb = global[key(x + o.0, y + o.1, z + o.2)], primary[nb] != label { votes.append(primary[nb]) }
                        }
                        guard !votes.isEmpty else { continue }
                        // Counter.most_common(1): highest count, ties to the label seen first
                        var counts: [Int: Int] = [:], firstSeen: [Int: Int] = [:]
                        for (position, v) in votes.enumerated() { counts[v, default: 0] += 1; if firstSeen[v] == nil { firstSeen[v] = position } }
                        let vote = counts.keys.sorted { counts[$0]! > counts[$1]! || (counts[$0]! == counts[$1]! && firstSeen[$0]! < firstSeen[$1]!) }[0]
                        primary[g] = vote
                        mh[label][g] = false; mh[vote][g] = true
                        changed = true
                    }
                }
            }
            if !changed { break }
        }
    }
}
