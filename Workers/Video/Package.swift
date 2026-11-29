// swift-tools-version: 6.1
// SPDX-License-Identifier: MIT
import PackageDescription
let mlx: [Target.Dependency] = [
    .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift"), .product(name: "MLXFast", package: "mlx-swift"),
    .product(name: "MLXRandom", package: "mlx-swift")
]
// Video generation (LTX-2.5 Fast). LTXVideo is the model (ported from xocialize/ltx-2-mlx-swift, see PORTED-FROM.md);
// VideoWorker is the ArsenalWire adapter. Libraries only: Workers/Package.swift owns the tests and the build.
let package = Package(
    name: "Video", platforms: [.macOS("26.0")],
    products: [
        .library(name: "LTXVideo", targets: ["LTXVideo"]),
        .library(name: "VideoWorker", targets: ["VideoWorker"])
    ],
    dependencies: [
        .package(path: "../IntegrationKit"),
        .package(url: "https://github.com/ml-explore/mlx-swift.git", revision: "901941965d82e4a216d4d117231d847d194c563d"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm.git", revision: "bd4b7434e6bdb588c7ef55706ff8904cb7fd4c57"),
        .package(url: "https://github.com/huggingface/swift-transformers.git", revision: "150169bfba0889c229a2ce7494cf8949f18e6906")
    ],
    targets: [
        .target(
            name: "LTXVideo",
            dependencies: mlx + [
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(
            name: "VideoWorker",
            dependencies: ["LTXVideo", .product(name: "IntegrationKit", package: "IntegrationKit")] + mlx,
            swiftSettings: [.swiftLanguageMode(.v5)])
    ])
