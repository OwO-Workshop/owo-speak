// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "owo-speak-v2",
    platforms: [
        .macOS(.v15),
    ],
    products: [
        .library(name: "OwoSpeakCore", targets: ["OwoSpeakCore"]),
        .library(name: "OwoSpeakXPC", targets: ["OwoSpeakXPC"]),
        .library(name: "SpeakSkin", targets: ["SpeakSkin"]),
        .executable(name: "owo-speak", targets: ["OwoSpeakApp"]),
        .executable(name: "owo-core-xpc", targets: ["OwoSpeakXPCService"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/OwO-Workshop/owo-macros-v2.git",
            revision: "e7fa91f056853c1b36b6eccd14722fbad791689b"
        ),
    ],
    targets: [
        .target(
            name: "OwoSpeakCore",
            dependencies: [
                .product(name: "OwoCtlSwift", package: "owo-macros-v2"),
            ],
            path: "Sources/OwoSpeakCore"
        ),
        .target(
            name: "OwoSpeakXPC",
            dependencies: ["OwoSpeakCore"],
            path: "Sources/OwoSpeakXPC/Lib"
        ),
        .executableTarget(
            name: "OwoSpeakXPCService",
            dependencies: ["OwoSpeakCore", "OwoSpeakXPC"],
            path: "Sources/OwoSpeakXPC/Service"
        ),
        .target(
            name: "SpeakSkin",
            dependencies: [
                "OwoSpeakCore",
                "OwoSpeakXPC",
                .product(name: "OwoCtlSwift", package: "owo-macros-v2"),
            ],
            path: "Sources/SpeakSkin"
        ),
        .executableTarget(
            name: "OwoSpeakApp",
            dependencies: [
                "OwoSpeakCore",
                "OwoSpeakXPC",
                "SpeakSkin",
                .product(name: "OwoCtlSwift", package: "owo-macros-v2"),
            ],
            path: "Sources/OwoSpeakApp"
        ),
        .testTarget(
            name: "OwoSpeakCoreTests",
            dependencies: [
                "OwoSpeakCore",
                "OwoSpeakXPC",
                .product(name: "OwoCtlSwift", package: "owo-macros-v2"),
            ],
            path: "Tests/OwoSpeakCoreTests"
        ),
        .testTarget(
            name: "SpeakSkinTests",
            dependencies: [
                "OwoSpeakCore",
                "OwoSpeakXPC",
                "SpeakSkin",
                .product(name: "OwoCtlSwift", package: "owo-macros-v2"),
            ],
            path: "Tests/SpeakSkinTests"
        ),
    ]
)
