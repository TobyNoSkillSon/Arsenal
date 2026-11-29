// Vendored model implementation; source and adaptations: Workers/Perception/licenses/MLXRFDETR/PORTED-FROM.md
// Two-stage encoder + Decoder (Transformer).
//
// The two-stage encoder selects top-K queries from the projected feature map,
// refines box proposals, and feeds them into the decoder with learnable queries.
//
// PORT FROM: roboflow/rf-detr src/rfdetr/models/transformer.py (Transformer)

import Foundation
import MLX
import MLXNN

/// Two-stage encoder selection + Decoder.
public final class Transformer: Module {
    @ModuleInfo(key: "enc_output") public var encOutput: [Linear]
    @ModuleInfo(key: "enc_output_norm") public var encOutputNorm: [LayerNorm]
    @ModuleInfo(key: "enc_out_class_embed") public var encOutClassEmbed: [Linear]
    @ModuleInfo(key: "enc_out_bbox_embed") public var encOutBBoxEmbed: [DecoderMLP]
    @ModuleInfo(key: "decoder") public var decoder: Decoder

    public let config: RFDETRConfig

    public init(config: RFDETRConfig) {
        self.config = config
        let d = config.hiddenDim
        let nGroups = config.groupDetr

        self._encOutput = ModuleInfo(
            wrappedValue: (0..<nGroups).map { _ in Linear(d, d) },
            key: "enc_output"
        )
        self._encOutputNorm = ModuleInfo(
            wrappedValue: (0..<nGroups).map { _ in LayerNorm(dimensions: d) },
            key: "enc_output_norm"
        )
        self._encOutClassEmbed = ModuleInfo(
            wrappedValue: (0..<nGroups).map { _ in Linear(d, config.numClasses) },
            key: "enc_out_class_embed"
        )
        self._encOutBBoxEmbed = ModuleInfo(
            wrappedValue: (0..<nGroups).map { _ in DecoderMLP(inputDim: d, hiddenDim: d, outputDim: 4, numLayers: 3) },
            key: "enc_out_bbox_embed"
        )

        self._decoder = ModuleInfo(
            wrappedValue: Decoder(config: config),
            key: "decoder"
        )

        super.init()
    }

    // MARK: - Two-stage query selection
    /// The `k` largest scores' positions, highest first; equal scores keep position order (torch.topk's order on the
    /// maker's reference path). NaN sorts last.
    /// `topKIndices` for each image of a batch: `scores` is row-major [batches, positions]; the result is row-major
    /// [batches, k] of positions within each image's own row.
    static func batchedTopK(_ scores: [Float], batches: Int, k: Int) -> [Int32] {
        let positions = scores.count / max(batches, 1)
        return (0..<batches).flatMap { b in topKIndices(Array(scores[(b * positions)..<((b + 1) * positions)]), k: k).map(Int32.init) }
    }

    static func topKIndices(_ scores: [Float], k: Int) -> [Int] {
        func key(_ index: Int) -> Float { scores[index].isNaN ? -Float.infinity : scores[index] }
        let order = scores.indices.sorted { key($0) != key($1) ? key($0) > key($1) : $0 < $1 }
        return Array(order.prefix(k))
    }

    public func twoStageSelect(
        _ memory: MLXArray,
        spatialShapes: [(Int, Int)],
        groupIdx: Int = 0,
        selection: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        // swiftlint:disable:next identifier_name
        let B = memory.dim(0)
        let nq = config.numQueries

        // Generate grid proposals in [0,1] coordinate space (multi-level)
        let gridProposals = genEncoderOutputProposals(spatialShapes: spatialShapes) // (sum(Hi*Wi), 4)

        // Project encoder features
        let output = encOutputNorm[groupIdx](encOutput[groupIdx](memory))

        // Classify all positions
        let clsLogits = encOutClassEmbed[groupIdx](output) // (B, HW, numClasses)

        // Predict box refinements
        let bboxDelta = encOutBBoxEmbed[groupIdx](output) // (B, HW, 4)
        let proposals = gridProposals.expandedDimensions(axis: 0) // (1, HW, 4)

        let encOutputsCoord: MLXArray
        if config.bboxReparam {
            // Parametric: delta_cxcy * proposal_wh + proposal_center (last-axis split)
            let dParts = bboxDelta.split(parts: 2, axis: -1) // [(B,HW,2), (B,HW,2)]
            let pParts = proposals.split(parts: 2, axis: -1) // [(1,HW,2), (1,HW,2)]
            let encCxcy = dParts[0] * pParts[1] + pParts[0]
            let encWh = exp(dParts[1]) * pParts[1]
            encOutputsCoord = concatenated([encCxcy, encWh], axis: -1)
        } else {
            encOutputsCoord = bboxDelta + inverseSigmoid(proposals)
        }

        // Top-K selection by max class score
        let maxScores = clsLogits.max(axis: -1) // (B, HW)
        // Selected on the host as torch.topk does (score descending, ties by position ascending): each rank pairs with
        // its own learned query and reference point, so a different order of tied FP16 scores changes the detections.
        let topkIndices =
            selection
            ?? MLXArray(Self.batchedTopK(maxScores.asType(.float32).asArray(Float.self), batches: B, k: nq), [B, nq])

        // Gather selected features and boxes
        let topkExp = topkIndices.expandedDimensions(axis: -1)
        let indicesFeat = broadcast(topkExp, to: [B, nq, output.dim(-1)])
        let selectedFeat = takeAlong(output, indicesFeat, axis: 1)
        let indicesBox = broadcast(topkExp, to: [B, nq, 4])
        let selectedBoxes = takeAlong(encOutputsCoord, indicesBox, axis: 1)

        let refpointEmbedTS = stopGradient(selectedBoxes) // (B, nq, 4)
        let memoryTS = selectedFeat

        return (refpointEmbedTS, memoryTS)
    }

    // MARK: - Full forward

    public func callAsFunction(
        _ memory: MLXArray,
        spatialShapes: [(Int, Int)],
        queryFeat: MLXArray,
        refpointEmbed: MLXArray,
        bboxEmbed: DecoderMLP,
        selection: MLXArray? = nil
    ) -> (MLXArray, MLXArray) {
        // swiftlint:disable:next identifier_name
        let B = memory.dim(0)
        let nq = config.numQueries
        let d = config.hiddenDim

        // At inference, use only group 0
        let qf = queryFeat[0..<nq, 0...] // (nq, D)
        let rp = refpointEmbed[0..<nq, 0...] // (nq, 4)

        // Two-stage query selection
        let (refpointEmbedTS, _) = twoStageSelect(memory, spatialShapes: spatialShapes, groupIdx: 0, selection: selection)

        // Combine learnable refpoint with two-stage proposals
        let combinedRefpoints: MLXArray
        if config.bboxReparam {
            let rpBroad = rp.expandedDimensions(axis: 0) // (1, nq, 4)
            let rpParts = rpBroad.split(parts: 2, axis: -1) // [(1,nq,2), (1,nq,2)]
            let tsParts = refpointEmbedTS.split(parts: 2, axis: -1) // [(B,nq,2), (B,nq,2)]
            let refCxcy = rpParts[0] * tsParts[1] + tsParts[0]
            let refWH = exp(rpParts[1]) * tsParts[1]
            combinedRefpoints = concatenated([refCxcy, refWH], axis: -1)
        } else {
            combinedRefpoints = rp.expandedDimensions(axis: 0) + refpointEmbedTS
        }

        // tgt is JUST the query features (not enriched with encoder features)
        let tgt = broadcast(qf.expandedDimensions(axis: 0), to: [B, nq, d])

        let (hs, refUnsig) = decoder(tgt, memory: memory, referencePointsUnsigmoid: combinedRefpoints, spatialShapes: spatialShapes, bboxEmbed: bboxEmbed)

        return (hs, refUnsig)
    }
}
