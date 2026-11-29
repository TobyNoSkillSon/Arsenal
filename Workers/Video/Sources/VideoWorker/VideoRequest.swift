// SPDX-License-Identifier: MIT
import Foundation
import ArsenalWire
import IntegrationKit

/// One generate_video / image_to_video request, validated before anything loads onto the GPU.
///
/// LTX-2.5 Fast runs two stages: 8 steps at half size, a 2x latent upscale, 3 steps at full size. The VAE compresses
/// 32x in space and 8x in time, so the full size must be a multiple of 64 (half size a multiple of 32) and the frame count
/// 8k+1. Duration in seconds is rounded to the nearest such frame count at the chosen rate.
struct VideoRequest: Equatable {
    var prompt: String
    var width: Int
    var height: Int
    var frames: Int
    var fps: Double
    var seed: UInt64
    var image: URL?

    static let defaultWidth = 512, defaultHeight = 896, defaultDuration = 5.0, defaultFPS = 24.0
    static let sides = 256...1280
    static let durations = 1.0...10.0
    static let rates: Set<Double> = [24, 25, 30]
    /// Pixels x frames per request. 512x896x241 (10 s) is twice the measured 5 s clip (peak 26 GB at int8); larger
    /// requests are refused rather than risk swap on a 128 GB Mac. Not measured beyond 121 frames.
    static let maxVoxels = 512 * 896 * 241

    static func failure(_ message: String) -> WorkerFailure { WorkerFailure(code: "invalid_request", message: message) }

    static func frames(duration: Double, fps: Double) -> Int { Int((duration * fps / 8).rounded()) * 8 + 1 }

    static func parse(_ operation: String, _ input: JSONObject, randomSeed: () -> UInt64 = { UInt64.random(in: 0...UInt64(UInt32.max)) }) throws -> VideoRequest {
        guard ["generate_video", "image_to_video"].contains(operation) else { throw failure("Unsupported operation: \(operation)") }
        let prompt = (input["prompt"]?.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { throw failure("prompt is required.") }
        func integer(_ key: String, _ fallback: Int) throws -> Int {
            guard let value = input[key] else { return fallback }
            guard let number = value.number, number.isFinite, number.rounded() == number else { throw failure("\(key) must be an integer.") }
            return Int(number)
        }
        let width = try integer("width", defaultWidth), height = try integer("height", defaultHeight)
        for (name, side) in [("width", width), ("height", height)] {
            guard sides.contains(side), side % 64 == 0 else { throw failure("\(name) must be a multiple of 64 from \(sides.lowerBound) to \(sides.upperBound).") }
        }
        let fps = input["fps"]?.number ?? defaultFPS
        guard rates.contains(fps) else { throw failure("fps must be 24, 25 or 30.") }
        let duration = input["duration"]?.number ?? defaultDuration
        guard duration.isFinite, durations.contains(duration) else { throw failure("duration must be from 1 to 10 seconds.") }
        let frames = Self.frames(duration: duration, fps: fps)
        guard width * height * frames <= maxVoxels else {
            throw failure("\(width)x\(height) for \(String(format: "%g", duration)) s is past this model's bound (512x896 for 10 s at 24 fps); shorten the clip or lower the size.")
        }
        var seed: UInt64
        if let raw = input["seed"] {
            guard let number = raw.number, number.isFinite, number.rounded() == number, (0...Double(UInt32.max)).contains(number) else {
                throw failure("seed must be an integer from 0 to 4294967295.")
            }
            seed = UInt64(number)
        } else {
            seed = randomSeed()
        }
        var image: URL?
        if operation == "image_to_video" {
            guard let path = input["image"]?.object?["path"]?.string, !path.isEmpty else { throw failure("image_to_video needs image: {path}.") }
            image = URL(fileURLWithPath: path)
        }
        return VideoRequest(prompt: prompt, width: width, height: height, frames: frames, fps: fps, seed: seed, image: image)
    }
}
