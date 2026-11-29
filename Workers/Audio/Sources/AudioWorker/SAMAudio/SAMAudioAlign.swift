import Foundation
import MLX
import MLXNN

/// Embeds temporal anchors and injects them into time-aligned features.
public final class EmbedAnchors: Module {
    @ModuleInfo(key: "embed") var embed: Embedding
    @ModuleInfo(key: "gate") var gate: MLXArray
    @ModuleInfo(key: "proj") var proj: Linear

    public init(
        numEmbeddings: Int,
        embeddingDim: Int,
        outDim: Int
    ) {
        self._embed.wrappedValue = Embedding(embeddingCount: numEmbeddings + 1, dimensions: embeddingDim)
        self._gate.wrappedValue = MLXArray([Float(0)])
        self._proj.wrappedValue = Linear(embeddingDim, outDim, bias: false)
    }

    public func callAsFunction(
        _ x: MLXArray,
        anchorIDs: MLXArray? = nil,
        anchorAlignment: MLXArray? = nil
    ) -> MLXArray {
        guard let anchorIDs, let anchorAlignment else {
            return x
        }

        let gatheredIDs = MLX.takeAlong(anchorIDs, anchorAlignment, axis: 1)
        let embs = embed(gatheredIDs)
        let projected = proj(embs)
        return x + MLX.tanh(gate) * projected
    }
}
