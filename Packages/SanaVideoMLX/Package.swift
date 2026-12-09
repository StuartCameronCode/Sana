// swift-tools-version: 6.2
// SanaVideoMLX: MLX Swift port of the SANA-Video 2.5 transformer, samplers, VAE decoders and text encoder.
// Depends only on mlx-swift. Build and test with xcodebuild (SwiftPM on the command line cannot build the
// Metal shaders): see scripts/test.sh.
import PackageDescription

let package = Package(
    name: "SanaVideoMLX",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "SanaVideoMLX", targets: ["SanaVideoMLX"])
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0"))
    ],
    targets: [
        .target(
            name: "SanaVideoMLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "SanaVideoMLXTests",
            dependencies: ["SanaVideoMLX"],
            resources: [.copy("Fixtures")]
        ),
    ],
    swiftLanguageModes: [.v6]
)
