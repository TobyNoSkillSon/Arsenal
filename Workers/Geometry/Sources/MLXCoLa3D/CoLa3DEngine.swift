// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import MLXRandom
import MLXMesh
import MLXTrellis
import ArsenalWire

/// One decomposed object: a triangle mesh in the scene's shared [-0.5, 0.5]³ frame (TRELLIS.2 axes, Z up).
public struct SceneObject {
    public let vertices: [Float] // [V*3]
    public let faces: [Int32] // [F*3]
    public let latentVoxels: Int
}

public struct DecomposedScene {
    public let objects: [SceneObject]
    public let latentVoxels: Int
    public let utoniaHitRate: Double
    public let surfaceVoxels: Int
}

/// CoLa3D Free mode (q8), as `run_inference.run_single_scene` runs it with configs/inference/q8.json:
/// DINOv3 → sparse-structure flow (16³ → 64³ occupancy) → shape-latent flow at 1024 on those voxels → scene mesh →
/// 1024³ surface voxels → Utonia → decomposition head → standard post-process → one geometry-decoder pass per object.
public final class CoLa3DEngine {
    let spec: CoLa3DSpec
    let ss: SparseStructureFlowModel
    let ssDecoder: SparseStructureDecoder
    let shapeFlow: SLatFlowModel
    let decoder: ShapeSlatDecoder
    let dino: DINOv3
    public let head: CoLa3DHead
    public let utonia: Utonia
    let shapeMean, shapeStd: MLXArray
    let ssSampler: [String: Any], slatSampler: [String: Any]

    public init(banks: [String: TrellisWeights], spec: CoLa3DSpec, pipeline: [String: Any]) throws {
        self.spec = spec
        func bank(_ name: String) throws -> TrellisWeights {
            guard let b = banks[name] else { throw WorkerFailure(code: "invalid_model", message: "Missing CoLa3D component: " + name) }
            return b
        }
        let t = spec.trellis
        ss = SparseStructureFlowModel(weights: try bank("struct_flow"), numBlocks: t.blocks, resolution: t.ssResolution, numHeads: t.heads)
        ssDecoder = SparseStructureDecoder(weights: try bank("struct_dec"), channels: t.ssDecoderChannels)
        shapeFlow = SLatFlowModel(weights: try bank("shape_flow"), numBlocks: t.blocks, numHeads: t.heads)
        decoder = ShapeSlatDecoder(weights: try bank("geometry_dec"), channels: t.decoderChannels, blocks: t.decoderBlocks)
        dino = DINOv3(weights: try bank("dino"), hidden: t.condition, numHeads: spec.lab ? 4 : 16, numLayers: spec.lab ? 1 : 24)
        head = CoLa3DHead(weights: try bank("head"), config: spec.head)
        utonia = Utonia(weights: try bank("utonia"), config: spec.utonia)
        let args = pipeline["args"] as? [String: Any] ?? [:]
        func normalization(_ key: String, fallback: Float) throws -> MLXArray {
            if spec.lab { return MLXArray([Float](repeating: fallback, count: 32)).asType(.float16) }
            guard let group = args["shape_slat_normalization"] as? [String: Any], let values = group[key] as? [Double], values.count == 32,
                values.allSatisfy(\.isFinite), key != "std" || values.allSatisfy({ $0 > 0 })
            else { throw WorkerFailure(code: "invalid_model", message: "Missing or invalid shape latent normalization in pipeline.json.") }
            return MLXArray(values.map(Float.init)).asType(.float16)
        }
        shapeMean = try normalization("mean", fallback: 0)
        shapeStd = try normalization("std", fallback: 1)
        ssSampler = (args["sparse_structure_sampler"] as? [String: Any])?["params"] as? [String: Any] ?? [:]
        slatSampler = (args["shape_slat_sampler"] as? [String: Any])?["params"] as? [String: Any] ?? [:]
    }

    /// Arsenal's QEM simplification per object, the face budget shared in proportion to each object's raw face count
    /// (at least `floor` faces each). The maker exports the raw dual-grid meshes, which at 1024 run to millions of faces.
    public static func simplify(_ objects: [SceneObject], totalFaces: Int, floor: Int = 2000, checkpoint: () throws -> Void = {}) throws -> [SceneObject] {
        let raw = objects.map { $0.faces.count / 3 }, total = raw.reduce(0, +)
        guard total > totalFaces else { return objects }
        return try objects.enumerated().map { index, object in
            try checkpoint()
            let target = Swift.max(floor, Int(Double(totalFaces) * Double(raw[index]) / Double(total)))
            guard raw[index] > target else { return object }
            let mesh = Mesh(
                vertices: MLXArray(object.vertices, [object.vertices.count / 3, 3]), faces: MLXArray(object.faces, [raw[index], 3]))
            let simplified = try mesh.simplify(targetNumFaces: target, checkpoint: checkpoint)
            eval(simplified.vertices, simplified.faces)
            Memory.clearCache()
            return SceneObject(
                vertices: simplified.vertices.asType(.float32).asArray(Float.self), faces: simplified.faces.asType(.int32).asArray(Int32.self),
                latentVoxels: object.latentVoxels)
        }
    }

    func number(_ params: [String: Any], _ key: String, _ fallback: Float) -> Float { (params[key] as? Double).map(Float.init) ?? fallback }
    func interval(_ params: [String: Any]) -> (Float, Float) {
        guard let v = params["guidance_interval"] as? [Double], v.count == 2 else { return (0.6, 1.0) }
        return (Float(v[0]), Float(v[1]))
    }

    /// Geometry decoder → raw dual-grid triangle mesh at `resolution` (FlexiDualGridVaeDecoder.forward, eval).
    public func decodeMesh(latent: MLXArray, coords: MLXArray, resolution: Int, checkpoint: () throws -> Void) throws -> (vertices: [Float], faces: [Int32])? {
        let out = try decoder(SparseTensor(feats: latent, coords: coords), checkpoint: checkpoint)
        eval(out.feats, out.coords)
        guard out.count > 0 else { return nil }
        let f = out.feats.asType(.float32)
        let dv = 2 * MLX.sigmoid(f[0..., 0..<3]) - 0.5 // (1 + 2·margin)·σ − margin, margin 0.5
        let inter = f[0..., 3..<6] .> 0
        let ql = MLX.maximum(f[0..., 6..<7], 0) + MLX.log(1 + MLX.exp(-MLX.abs(f[0..., 6..<7]))) // softplus
        let (v, faces) = DualGridMesh.extract(coords: out.coords[0..., 1..<4], dualVerts: dv, intersected: inter, quadLerp: ql, gridSize: Float(resolution))
        eval(v, faces)
        guard faces.dim(0) > 0 else { return nil }
        return (v.asType(.float32).asArray(Float.self), faces.asType(.int32).asArray(Int32.self))
    }

    public func generate(
        pixels: MLXArray, steps: Int, seed: UInt64, minTokens: Int = 3, cancellation: NativeCancellation, log: (String) -> Void
    ) throws -> DecomposedScene {
        let check = { try cancellation.check() }
        let size512 = spec.lab ? 32 : 512, size1024 = spec.lab ? 64 : 1024
        log("Encoding image")
        let cond512 = try dino(pixels.asType(.float16), checkpoint: check); eval(cond512); try check()
        let cond1024 = try dino(CoLa3DImage.upsample(pixels, to: size1024 * pixels.dim(2) / size512).asType(.float16), checkpoint: check)
        eval(cond1024); try check()

        log("Sampling scene structure")
        let r = spec.trellis.ssResolution
        let noise = SSGrid.noise(resolution: r, seed: seed).asType(.float16)
        let phases = SSGrid.ropePhases(resolution: r, headDim: spec.trellis.channels / spec.trellis.heads)
        let latent = try FlowEulerSampler.sampleSS(
            model: ss, noise: noise, cond: cond512, negCond: MLXArray.zeros(cond512.shape, dtype: .float16), phases: phases, steps: steps,
            guidanceStrength: number(ssSampler, "guidance_strength", 7.5), guidanceRescale: number(ssSampler, "guidance_rescale", 0.7),
            guidanceInterval: interval(ssSampler), rescaleT: number(ssSampler, "rescale_t", 5), checkpoint: check)
        let coords = ssDecoder.coords(ssDecoder(latent))
        eval(coords); try check()
        guard coords.dim(0) > 0 else { throw WorkerFailure(code: "empty_geometry", message: "CoLa3D predicted no occupied voxels for this image.") }

        log("Sampling scene shape")
        MLXRandom.seed(seed &+ 1)
        let shapeNoise = MLXRandom.normal([coords.dim(0), 32]).asType(.float16)
        let sampled = try FlowEulerSampler.sampleSLat(
            model: shapeFlow, noiseFeats: shapeNoise, coords: coords, cond: cond1024, negCond: MLXArray.zeros(cond1024.shape, dtype: .float16),
            steps: steps, guidanceStrength: number(slatSampler, "guidance_strength", 7.5), guidanceRescale: number(slatSampler, "guidance_rescale", 0.5),
            guidanceInterval: interval(slatSampler), rescaleT: number(slatSampler, "rescale_t", 3), checkpoint: check)
        let slat = (sampled * shapeStd + shapeMean).asType(.float16)
        eval(slat); try check()

        let resolution = spec.lab ? 64 : 1024
        log("Decoding scene")
        guard let scene = try decodeMesh(latent: slat, coords: coords, resolution: resolution, checkpoint: check) else {
            throw WorkerFailure(code: "empty_geometry", message: "CoLa3D decoded an empty scene.")
        }
        let voxels = SurfaceVoxels.voxelize(vertices: scene.vertices, faces: scene.faces, resolution: resolution)
        try check()
        guard !voxels.isEmpty else { throw WorkerFailure(code: "empty_geometry", message: "CoLa3D's scene mesh covers no voxels.") }

        log("Reading scene points")
        let (pointFeats, pointGrid) = try utonia(voxels: voxels, checkpoint: check)
        let latentXYZ = coords[0..., 1..<4].asType(.int32).asArray(Int32.self)
        let (aligned, hitRate) = Utonia.align(pointFeats, grid: pointGrid, to: latentXYZ)
        eval(aligned); try check()

        log("Separating objects")
        let (logits, _, _) = try head(latent: slat, utonia: aligned.asType(.float16), coords: coords[0..., 1..<4], image: cond512[0], checkpoint: check)
        let segmentation = SceneSegmentation.standard(
            logits: logits.asType(.float32).asArray(Float.self), queries: spec.head.queries, coords: latentXYZ)
        try check()

        log("Decoding objects")
        var objects: [SceneObject] = []
        for part in segmentation.multihot {
            try check()
            let rows = part.enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
            guard rows.count >= minTokens else { continue }
            let index = MLXArray(rows)
            let partCoords = MLX.concatenated([MLXArray.zeros([rows.count, 1], dtype: .int32), coords.take(index, axis: 0)[0..., 1..<4].asType(.int32)], axis: 1)
            guard let mesh = try decodeMesh(latent: slat.take(index, axis: 0), coords: partCoords, resolution: resolution, checkpoint: check) else { continue }
            objects.append(SceneObject(vertices: mesh.vertices, faces: mesh.faces, latentVoxels: rows.count))
            Memory.clearCache()
        }
        guard !objects.isEmpty else { throw WorkerFailure(code: "empty_geometry", message: "CoLa3D found no object with geometry.") }
        return DecomposedScene(objects: objects, latentVoxels: coords.dim(0), utoniaHitRate: hitRate, surfaceVoxels: voxels.count / 3)
    }
}
