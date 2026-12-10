// swift-tools-version: 6.2
// ReelStudioKit: the app's logic without SwiftUI (ReelStudioCore), the XPC wire protocol and client
// (GenerationXPC), and the helper's job runner (GenerationServer). Build and test with xcodebuild
// (scripts/test.sh): SanaPipeline links MLX, whose Metal shaders SwiftPM can't build on the command line.
import PackageDescription

let package = Package(
    name: "ReelStudioKit",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "ReelStudioCore", targets: ["ReelStudioCore"]),
        .library(name: "GenerationXPC", targets: ["GenerationXPC"]),
        .library(name: "GenerationServer", targets: ["GenerationServer"]),
    ],
    dependencies: [
        .package(path: "../SanaPipeline"),
    ],
    targets: [
        .target(
            name: "GenerationXPC",
            dependencies: [.product(name: "SanaPipeline", package: "SanaPipeline")]
        ),
        .target(
            name: "ReelStudioCore",
            dependencies: ["GenerationXPC", .product(name: "SanaPipeline", package: "SanaPipeline")]
        ),
        .target(
            name: "GenerationServer",
            dependencies: ["GenerationXPC", .product(name: "SanaPipeline", package: "SanaPipeline")]
        ),
        .testTarget(name: "ReelStudioCoreTests", dependencies: ["ReelStudioCore", "GenerationServer"]),
        .testTarget(name: "GenerationXPCTests", dependencies: ["GenerationXPC", "GenerationServer", "ReelStudioCore"]),
    ],
    swiftLanguageModes: [.v6]
)
