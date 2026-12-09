// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "OwOCameraExtension",
    platforms: [
        .macOS(.v15),
    ],
    products: [
        .library(
            name: "OwOCameraCore",
            targets: ["OwOCameraCore"]
        ),
        .executable(
            name: "OwOCameraExtension",
            targets: ["OwOCameraExtension"]
        ),
    ],
    targets: [
        .target(
            name: "OwOCameraCore",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreText"),
                .linkedFramework("CoreFoundation"),
            ]
        ),
        .executableTarget(
            name: "OwOCameraExtension",
            dependencies: ["OwOCameraCore"],
            linkerSettings: [
                .linkedFramework("CoreMediaIO"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("Metal"),
            ]
        ),
        .testTarget(
            name: "OwOCameraCoreTests",
            dependencies: ["OwOCameraCore"]
        ),
    ]
)
