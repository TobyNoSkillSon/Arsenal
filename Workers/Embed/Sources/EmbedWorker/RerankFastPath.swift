// swiftlint:disable identifier_name shorthand_operator
// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXNN

/// Qwen3-Reranker's fast path. Every prompt of one request starts with the same tokens (system message, instruction,
/// query, "<Document>:"), so their keys and values are computed once and reused, across requests too while the shared
/// tokens are identical. Each document's own tokens then run in length-sorted batches padded on the right: under the
/// causal mask a real token never sees the padding after it, and every row starts at the same position, so one RoPE
/// offset serves the batch. The last layer runs only each document's final token, the one the score reads.
/// The default since 12 Nov 2026 (models/qwen3-reranker-8b/log/002-fast-path.md); `ARSENAL_RERANK_PATH=stock` selects the
/// stock path (one full prompt per pass) for comparisons.
enum RerankPlan {
    /// The split point: the longest run of leading tokens every prompt shares with `reference` (the prompt of an empty
    /// document), leaving each prompt at least one own token. It depends on the instruction and query, not on the other
    /// documents in the request, except when a document is so short that its whole prompt lies inside the shared run.
    static func sharedLength(reference: [Int], prompts: [[Int]]) -> Int {
        var shared = reference.count
        for ids in prompts {
            var n = 0
            let bound = Swift.min(shared, ids.count - 1)
            while n < bound, ids[n] == reference[n] { n += 1 }
            shared = n
        }
        return Swift.max(0, shared)
    }

    /// Batches of document indices, longest first, so that rows × padded length stays within `budget` tokens and at
    /// most `maxRows` rows. A single document longer than the budget gets its own batch. Every row also attends over its
    /// own copy of the `prefix` shared tokens' keys and values, so rows × (prefix + padded length) also stays within
    /// `attentionBudget`: 32,768 tokens is about 134 MB of keys and values per layer at FP16 (8 KV heads × 128, derived)
    /// and never binds on a 415-token shared prefix with documents cut to 640 tokens.
    static let attentionBudget = 32768
    static func batches(lengths: [Int], budget: Int, maxRows: Int, prefix: Int = 0) -> [[Int]] {
        let order = lengths.indices.sorted { lengths[$0] == lengths[$1] ? $0 < $1 : lengths[$0] > lengths[$1] }
        var result: [[Int]] = [], current: [Int] = [], width = 0
        for index in order {
            let length = lengths[index]
            let widened = Swift.max(width, length)
            if !current.isEmpty,
                current.count >= maxRows || widened * (current.count + 1) > budget || (prefix + widened) * (current.count + 1) > attentionBudget
            {
                result.append(current); current = []; width = 0
            }
            current.append(index); width = Swift.max(width, length)
        }
        if !current.isEmpty { result.append(current) }
        return result
    }
}

/// Keys and values of the shared prompt tokens for every layer, valid only for exactly these token IDs on the model
/// that computed them (the adapter drops it on load and unload).
struct RerankPrefixState {
    let ids: [Int]
    let keys: [MLXArray]
    let values: [MLXArray]
    var bytes: Int { zip(keys, values).reduce(0) { $0 + $1.0.nbytes + $1.1.nbytes } }
}

extension Attention {
    /// Queries, keys and values of `x` ([B, L, D]) at positions `offset ..< offset + L`, normalized and rotated, as
    /// [B, heads, L, headDim]: the same operations the stock forward runs.
    func projected(_ x: MLXArray, offset: Int) -> (MLXArray, MLXArray, MLXArray) {
        let (B, L) = (x.dim(0), x.dim(1))
        var queries = qNorm(wq(x).reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
        var keys = kNorm(wk(x).reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)
        queries = rope(queries, offset: offset)
        keys = rope(keys, offset: offset)
        return (queries, keys, values)
    }

    func attended(_ queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        let (B, L) = (queries.dim(0), queries.dim(2))
        let output = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        return wo(output.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

extension EmbedQwenModelInner {
    /// Keys and values of `ids` at every layer. The last layer's attention output and MLP are not needed for them.
    func prefixState(_ ids: [Int], cancellation: NativeCancellation) throws -> RerankPrefixState {
        var h = embedTokens(MLXArray(ids).reshaped(1, -1))
        var keys: [MLXArray] = [], values: [MLXArray] = []
        for (i, layer) in layers.enumerated() {
            try cancellation.check()
            let (q, k, v) = layer.attention.projected(layer.inputLayerNorm(h), offset: 0)
            keys.append(k); values.append(v)
            if i < layers.count - 1 {
                h = h + layer.attention.attended(q, keys: k, values: v, mask: .causal)
                h = h + layer.mlp(layer.postAttentionLayerNorm(h))
                eval(h, k, v)
            } else {
                eval(k, v)
            }
        }
        return RerankPrefixState(ids: ids, keys: keys, values: values)
    }

    /// Final-norm hidden state of each row's last real token. `ids` is [B, L] right-padded; `lengths[b]` real tokens
    /// in row b, every row continuing `prefix` at position `prefix.ids.count`.
    func suffixHidden(_ ids: MLXArray, lengths: [Int], prefix: RerankPrefixState, pruneLast: Bool = true, cancellation: NativeCancellation) throws -> MLXArray {
        let (B, L) = (ids.dim(0), ids.dim(1))
        let P = prefix.ids.count
        var h = embedTokens(ids)
        let last = MLXArray(lengths.map { Int32($0 - 1) })
        for (i, layer) in layers.enumerated() {
            try cancellation.check()
            let (q, k, v) = layer.attention.projected(layer.inputLayerNorm(h), offset: P)
            var keys = k, values = v
            if P > 0 {
                let pk = prefix.keys[i], pv = prefix.values[i]
                keys = concatenated([broadcast(pk, to: [B, pk.dim(1), P, pk.dim(3)]), k], axis: 2)
                values = concatenated([broadcast(pv, to: [B, pv.dim(1), P, pv.dim(3)]), v], axis: 2)
            }
            if i < layers.count - 1 || !pruneLast {
                h = h + layer.attention.attended(q, keys: keys, values: values, mask: .causal)
                h = h + layer.mlp(layer.postAttentionLayerNorm(h))
                eval(h)
            } else {
                // Only the final token of each row is read: its query, its residual row, then attention over the keys
                // up to and including itself, and the MLP for that one row.
                let index = last.reshaped(B, 1, 1, 1)
                let lastQuery = takeAlong(q, broadcast(index, to: [B, q.dim(1), 1, q.dim(3)]), axis: 2)
                let lastRow = takeAlong(h, broadcast(last.reshaped(B, 1, 1), to: [B, 1, h.dim(2)]), axis: 1)
                let visible = MLXArray(0..<Int32(P + L)).reshaped(1, 1, 1, P + L) .<= (last + Int32(P)).reshaped(B, 1, 1, 1)
                var row = lastRow + layer.attention.attended(lastQuery, keys: keys, values: values, mask: .array(visible))
                row = row + layer.mlp(layer.postAttentionLayerNorm(row))
                h = row
                eval(h)
            }
        }
        if !pruneLast { h = takeAlong(h, broadcast(last.reshaped(B, 1, 1), to: [B, 1, h.dim(2)]), axis: 1) }
        return norm(h).reshaped(B, -1)
    }
}
// swiftlint:enable identifier_name shorthand_operator
