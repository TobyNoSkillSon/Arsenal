// SPDX-License-Identifier: MIT
// Lab tool for the Z-Image port (never shipped). Real weights, run through scripts/mlock gpulock.
//   zimage-lab generate <z-image-turbo|nitrofusion2> <snapshot> <text-encoder asset> <vae asset> <seed> <steps> <width> <height> <out.png> <prompt>
//   zimage-lab fp16 <snapshot> <dit capture.safetensors>     one DiT step in FP16 against the BF16 mflux capture
import Flux2Klein
import Foundation
import MLX
import ZImage

func stat(_ a: MLXArray, _ b: MLXArray) -> (relL2: Float, cosine: Float, finite: Bool) {
    let x = a.asType(.float32).flattened(), y = b.asType(.float32).flattened()
    let finite = all(isFinite(x)).item(Bool.self)
    let rel = (norm(x - y) / norm(y)).item(Float.self)
    let cos = (sum(x * y) / (norm(x) * norm(y))).item(Float.self)
    return (rel, cos, finite)
}

let args = CommandLine.arguments
guard args.count >= 2 else { print("usage: see the header of zimage-lab/main.swift"); exit(2) }
// The metallib the repo's scripts build (Workers/.build/helpers/mlx-swift_Cmlx.bundle), as the tests take it.
if let path = ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] { GPU.metallib = URL(fileURLWithPath: path) }
Memory.cacheLimit = 256 << 20
switch args[1] {
case "generate":
    guard args.count >= 12, let variant = ZImageVariant(rawValue: args[2]), let seed = UInt64(args[6]), let steps = Int(args[7]),
        let width = Int(args[8]), let height = Int(args[9])
    else { print("bad generate arguments"); exit(2) }
    let url = { URL(fileURLWithPath: $0) }
    let start = Date()
    let pipeline = try ZImagePipeline.load(variant: variant, snapshot: url(args[3]), textEncoder: url(args[4]), vae: url(args[5]))
    print(String(format: "loaded in %.1f s; active %.1f GB", Date().timeIntervalSince(start), Double(Memory.activeMemory) / 1e9))
    let t0 = Date()
    let out = try pipeline.generate(prompt: args[11], width: width, height: height, steps: steps, seed: seed) { i, n in print("step \(i)/\(n)") }
    try PNG.write(out.pixels, width: out.width, height: out.height, to: url(args[10]))
    print(String(format: "image %dx%d in %.1f s; peak %.1f GB", out.width, out.height, Date().timeIntervalSince(t0), Double(Memory.peakMemory) / 1e9))
case "fp16":
    guard args.count >= 4 else { print("bad fp16 arguments"); exit(2) }
    let capture = try loadArrays(url: URL(fileURLWithPath: args[3]))
    let latents = capture["latents"]!, caption = capture["caption"]!, reference = capture["out_t0"]!
    for dtype in [DType.bfloat16, .float16] {
        let model = try ZImageWeights.transformer(directory: URL(fileURLWithPath: args[2]).appendingPathComponent("transformer"), dtype: dtype)
        let rope = ZImageRopeTables(gridH: latents.dim(1) / 2, gridW: latents.dim(2) / 2, captionLength: caption.dim(0), config: model.config)
        var peak: Float = 0
        let v = model(latents, t: 0, caption: caption.asType(dtype), rope: rope) { name, x in
            if name.hasPrefix("layer-") { peak = Swift.max(peak, MLX.abs(x).max().asType(.float32).item(Float.self)) }
        }
        eval(v)
        let s = stat(v, reference)
        print("\(dtype): finite \(s.finite), rel L2 \(s.relL2), cosine \(s.cosine), largest residual-stream value \(peak)")
        Memory.clearCache()
    }
default:
    print("unknown command \(args[1])"); exit(2)
}
