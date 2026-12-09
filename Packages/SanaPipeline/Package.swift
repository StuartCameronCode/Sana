// swift-tools-version: 6.2
// SanaPipeline: stage orchestration, memory guard, model store, MP4 muxer and the video25-cli tool.
// Build and test with xcodebuild (see scripts/test.sh and scripts/build-cli.sh).
import PackageDescription

let package = Package(
    name: "SanaPipeline",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "SanaPipeline", targets: ["SanaPipeline"]),
        .executable(name: "video25-cli", targets: ["video25-cli"]),
    ],
    dependencies: [
        .package(path: "../SanaVideoMLX"),
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0")),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.33.0")),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.5.0"),
    ],
    targets: [
        .target(
            name: "SanaPipeline",
            dependencies: [
                .product(name: "SanaVideoMLX", package: "SanaVideoMLX"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "video25-cli",
            dependencies: [
                "SanaPipeline",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .testTarget(
            name: "SanaPipelineTests",
            dependencies: ["SanaPipeline"]
        ),
    ],
    swiftLanguageModes: [.v6]
)
