// SPDX-License-Identifier: MIT
import Foundation
import Testing

/// The Python checks of the build, packaging and kit scripts, run with the default suite (CPU only, no model, no
/// network). scripts/test-updates.py, scripts/test-launch-services.py and kit/test_kit.py stay manual: they sign
/// fixture apps, register a fixture app with LaunchServices on the developer's Mac, or compile MLX.
struct ScriptTests {
    private let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    @Test func buildInfrastructure() throws { try script("scripts/test-build-infrastructure.py") }
    @Test func nativeLayoutAndBundledLicences() throws { try script("scripts/test-native-layout.py") }
    @Test func freshInstallSmokeReceipt() throws { try script("scripts/test-smoke-fresh-install.py") }
    @Test func qualityIdentities() throws { try script("scripts/test-quality-identities.py") }
    @Test func kitFolderCheck() throws { try script("kit/test_folder_check.py") }
    /// Every model and kind file the signed catalog lists matches the tracked file byte for byte, as the release build
    /// checks it (a comment edit in Resources/kinds once passed every test and stopped the release build).
    @Test func trackedFilesMatchTheSignedCatalog() throws {
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-inventory-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: destination) }
        // As assemble.sh lays it out: the signed catalog first, then the files it lists.
        try FileManager.default.createDirectory(at: destination.appendingPathComponent("catalog"), withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: root.appendingPathComponent("Resources/catalog/catalog.json"), to: destination.appendingPathComponent("catalog/catalog.json"))
        try script("scripts/bundle-inventory.py", arguments: ["copy", root.path, destination.path])
    }
    @Test func headlessCommands() throws {
        // The binaries of this build (scripts/test.sh names the stub worker; Arsenal sits beside it).
        let stub =
            ProcessInfo.processInfo.environment["ARSENAL_TEST_STUB_WORKER"].map(URL.init(fileURLWithPath:))
            ?? root.appendingPathComponent(".build/debug/arsenal-stub-worker")
        let app = stub.deletingLastPathComponent().appendingPathComponent("Arsenal")
        try script("scripts/test-headless-commands.py", arguments: ["--arsenal", app.path, "--stub-worker", stub.path])
    }

    private func script(_ name: String, arguments: [String] = []) throws {
        let process = Process(), output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = [root.appendingPathComponent(name).path] + arguments
        process.currentDirectoryURL = root
        process.standardOutput = output; process.standardError = output
        try process.run(); let data = output.fileHandleForReading.readDataToEndOfFile(); process.waitUntilExit()
        #expect(process.terminationStatus == 0, "\(name): \(String(decoding: data, as: UTF8.self).suffix(4000))")
    }
}
