// SPDX-License-Identifier: MIT
// SeedVR2's optimized transformer path (Arsenal fast path; ModelPrecision.FastPathGate admits it per Mac):
// 1. RoPE cos/sin tables computed once per window layout and shared by the blocks (stock recomputes them in every
//    block, for q and for k), applied by one compiled graph;
// 2. windows of equal size attend in one batched SDPA call (stock: one call per window, about 56 per block for a
//    2048 x 2560 output), text averaged across windows as stock does.
import Foundation
import MLX
import MLXFast

/// Not locked: one adapter owns one instance and the family worker serves its requests one at a time.
public final class SeedVR2FastPath: @unchecked Sendable {
    private var tables: [String: (vidCos: MLXArray, vidSin: MLXArray, txtCos: MLXArray, txtSin: MLXArray)] = [:]
    private var frequencyIDs: [ObjectIdentifier: Int] = [:]
    private var frequencies: [[Float]] = []
    public init() {}

    /// Drops the per-request tables (called at the start and end of each transformer pass).
    public func reset() { tables.removeAll() }

    func tables(_ rope: SeedVR2RoPE, windowShapes: [[Int]], txtLens: [Int])
        -> (vidCos: MLXArray, vidSin: MLXArray, txtCos: MLXArray, txtSin: MLXArray)
    {
        let id: Int
        if let known = frequencyIDs[ObjectIdentifier(rope)] {
            id = known
        } else {
            let key = rope.frequencyKey
            id =
                frequencies.firstIndex(of: key)
                ?? {
                    frequencies.append(key); return frequencies.count - 1
                }()
            frequencyIDs[ObjectIdentifier(rope)] = id
        }
        let key = "\(id)|\(windowShapes)|\(txtLens)"
        if let hit = tables[key] { return hit }
        let made = rope.mmTables(windowShapes: windowShapes, txtLens: txtLens)
        tables[key] = made
        return made
    }
}

extension MMAttention {
    /// Steps 3 to 5 of `callAsFunction` on the optimized path (same inputs and outputs).
    func fastWindows(
        qVid: MLXArray, kVid: MLXArray, vVid: MLXArray, qTxt: MLXArray, kTxt: MLXArray, vTxt: MLXArray,
        part: WindowPartitioner, txtLen: Int, lt: Int, fast: SeedVR2FastPath
    ) -> (vid: MLXArray, txt: MLXArray) {
        let inner = heads * headDim, nWin = part.windowShapes.count
        var qV = qVid, kV = kVid, qT = qTxt, kT = kTxt
        if ropeOnText {
            let t = fast.tables(rope, windowShapes: part.windowShapes, txtLens: Array(repeating: txtLen, count: nWin))
            qV = SeedVR2RoPE.rotaryCompiled([qVid, t.vidCos, t.vidSin])[0]
            kV = SeedVR2RoPE.rotaryCompiled([kVid, t.vidCos, t.vidSin])[0]
            qT = SeedVR2RoPE.rotaryCompiled([qTxt, t.txtCos, t.txtSin])[0]
            kT = SeedVR2RoPE.rotaryCompiled([kTxt, t.txtCos, t.txtSin])[0]
        } else {
            (qV, kV) = rope.applyVid(qVid, kVid, windowShapes: part.windowShapes)
        }
        // Windows grouped by token count, in first-appearance order; each group is one SDPA call.
        let vidLens = part.windowShapes.map { $0[0] * $0[1] * $0[2] }
        var offsets: [Int] = [], o = 0
        for l in vidLens { offsets.append(o); o += l }
        var groups: [(len: Int, windows: [Int])] = []
        for (i, l) in vidLens.enumerated() {
            if let g = groups.firstIndex(where: { $0.len == l }) { groups[g].windows.append(i) } else { groups.append((l, [i])) }
        }
        var vidBlocks: [MLXArray] = [], txtBlocks: [MLXArray] = [], order: [Int32] = [], txtOrder: [Int] = []
        for g in groups {
            let vl = g.len, n = g.windows.count
            let vidIdx = MLXArray(g.windows.flatMap { w in (offsets[w]..<(offsets[w] + vl)).map(Int32.init) })
            let txtIdx = MLXArray(g.windows.flatMap { w in ((w * lt)..<(w * lt + lt)).map(Int32.init) })
            func gather(_ vid: MLXArray, _ txt: MLXArray) -> MLXArray {
                concatenated([vid[vidIdx].reshaped([n, vl, heads, headDim]), txt[txtIdx].reshaped([n, lt, heads, headDim])], axis: 1)
                    .transposed(0, 2, 1, 3)
            }
            let out = MLXFast.scaledDotProductAttention(
                queries: gather(qV, qT), keys: gather(kV, kT), values: gather(vVid, vTxt), scale: scale, mask: .none
            )
            .transposed(0, 2, 1, 3).reshaped([n, vl + lt, inner])
            vidBlocks.append(out[0..., ..<vl].reshaped([n * vl, inner]))
            txtBlocks.append(out[0..., vl...])
            for w in g.windows { order += (offsets[w]..<(offsets[w] + vl)).map(Int32.init); txtOrder.append(w) }
        }
        // grouped position p holds windowed token order[p]; inverse it, then compose with the partition's reverse.
        var inverse = [Int32](repeating: 0, count: order.count)
        for (p, w) in order.enumerated() { inverse[Int(w)] = Int32(p) }
        let toOriginal = MLXArray(inverse)[part.reverseIdx]
        let vid = concatenated(vidBlocks, axis: 0)[toOriginal]
        // Text: mean over windows in window order, as stock stacks them.
        var byWindow = [Int](repeating: 0, count: nWin)
        for (p, w) in txtOrder.enumerated() { byWindow[w] = p }
        let txtAll = concatenated(txtBlocks, axis: 0) // [nWin, lt, inner] in group order
        let txt = mean(txtAll[MLXArray(byWindow.map(Int32.init))], axis: 0)
        return (vid, txt)
    }
}
