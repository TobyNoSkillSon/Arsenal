// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore

/// `[[asset]]` with `repo_type = "url"`: a file released only as a GitHub release download, pinned by URL, sha256 and size.
@Suite struct PinnedURLAssetTests {
    static let release = "https://github.com/ReLift3D/ReLift/releases/download/v1.0/released_checkpoint.pt"
    static let revision = "f940c103274943d0e7081cbe1eec9df17d8ae23b"

    @Test func onlyGitHubReleaseDownloadsOfTheAssetsOwnRepositoryAreAllowed() {
        #expect(PinnedURL.allowed(Self.release, repo: "ReLift3D/ReLift", file: "released_checkpoint.pt"))
        for bad in [
            "http://github.com/ReLift3D/ReLift/releases/download/v1.0/released_checkpoint.pt",
            "https://objects.githubusercontent.com/ReLift3D/ReLift/releases/download/v1.0/released_checkpoint.pt",
            "https://huggingface.co/ReLift3D/ReLift/resolve/main/released_checkpoint.pt",
            "https://github.com/Other/ReLift/releases/download/v1.0/released_checkpoint.pt",
            "https://github.com/ReLift3D/ReLift/releases/download/v1.0/other.pt",
            "https://github.com/ReLift3D/ReLift/releases/download/v1.0/released_checkpoint.pt?x=1",
            "https://github.com/ReLift3D/ReLift/archive/v1.0/released_checkpoint.pt",
            "https://user@github.com/ReLift3D/ReLift/releases/download/v1.0/released_checkpoint.pt",
            "https://github.com:8443/ReLift3D/ReLift/releases/download/v1.0/released_checkpoint.pt"
        ] {
            #expect(!PinnedURL.allowed(bad, repo: "ReLift3D/ReLift", file: "released_checkpoint.pt"), "\(bad)")
        }
    }

    static func asset(urls: [String: String]?, sha: Bool = true, bytes: Bool = true, type: String = "url") -> AssetSpec {
        AssetSpec(
            id: "corrector", repo: "ReLift3D/ReLift", repoType: type, revision: revision, files: ["released_checkpoint.pt"], licence: .spdx("MIT"),
            sha256: sha ? ["released_checkpoint.pt": String(repeating: "a", count: 64)] : nil, bytes: bytes ? ["released_checkpoint.pt": 10] : nil,
            urls: urls)
    }

    @Test func manifestValidationRequiresAllowedURLsAndPins() throws {
        let root = try FetchTests().temp(); defer { try? FileManager.default.removeItem(at: root) }
        let (folder, base) = try FetchTests().fixture(root)
        func problems(_ asset: AssetSpec) -> [String] {
            var model = base; model.assets = ["corrector"]; model.asset = [asset]
            return model.problems(folder: folder, requirePins: false).filter { $0.contains("asset") || $0.contains("URL") }
        }
        #expect(problems(Self.asset(urls: ["released_checkpoint.pt": Self.release])).isEmpty)
        // Pins are mandatory for a URL asset even when the validator does not require them elsewhere.
        #expect(!problems(Self.asset(urls: ["released_checkpoint.pt": Self.release], sha: false)).isEmpty)
        #expect(!problems(Self.asset(urls: ["released_checkpoint.pt": Self.release], bytes: false)).isEmpty)
        #expect(!problems(Self.asset(urls: ["released_checkpoint.pt": "https://example.com/released_checkpoint.pt"])).isEmpty)
        #expect(!problems(Self.asset(urls: nil)).isEmpty)
        #expect(!problems(Self.asset(urls: ["other.pt": Self.release])).isEmpty)
        // URLs belong to url assets only, and never to the model's own weights.
        #expect(!problems(Self.asset(urls: ["released_checkpoint.pt": Self.release], type: "model")).isEmpty)
        var model = base; model.weights.urls = ["weights.bin": Self.release]
        #expect(model.problems(folder: folder).contains { $0.contains("pinned URLs are for [[asset]] only") })
    }

    func client(_ server: StandIn, token: String? = "secret") -> HuggingFaceClient {
        var c = HuggingFaceClient(baseURL: server.url); c.stallTimeout = 10; c.maximumAttempts = 3; c.token = { token }; c.sendsTokenToLoopback = true
        c.pinnedHosts = ["127.0.0.1"]; c.pinnedRedirectHosts = ["127.0.0.1"]
        return c
    }

    @Test func pinnedDownloadResumesVerifiesAndNeverSendsTheToken() async throws {
        let root = try FetchTests().temp(); defer { try? FileManager.default.removeItem(at: root) }
        let server = try await StandIn(root: root); defer { server.stop() }
        let file = FetchTests().file()
        // `interrupted` drops the first transfer half way; the second resumes with a Range request.
        let interrupted = server.url.appendingPathComponent("x/interrupted/resolve/r/weights.bin")
        let first = try await client(server).downloadVerified(
            repo: "ReLift3D/ReLift", revision: Self.revision, file: file, directory: root.appendingPathComponent("a"), repoType: "url", pinnedURL: interrupted)
        #expect(try Data(contentsOf: first.url) == FetchTests.payload)
        // `gated-after-0` serves the file and records whether a token came with the request.
        let recorded = server.url.appendingPathComponent("x/gated-after-0/resolve/r/weights.bin")
        let second = try await client(server).downloadVerified(
            repo: "ReLift3D/ReLift", revision: Self.revision, file: file, directory: root.appendingPathComponent("b"), repoType: "url", pinnedURL: recorded)
        #expect(try Data(contentsOf: second.url) == FetchTests.payload)
        #expect(try String(contentsOf: root.appendingPathComponent("auth-gated-after-0"), encoding: .utf8) == "none")
    }

    @Test func pinnedDownloadRefusesHostsAndRedirectsOffTheAllowList() async throws {
        let root = try FetchTests().temp(); defer { try? FileManager.default.removeItem(at: root) }
        let server = try await StandIn(root: root); defer { server.stop() }
        let file = FetchTests().file()
        var strict = client(server); strict.pinnedHosts = PinnedURL.hosts
        await #expect(throws: (any Error).self) {
            _ = try await strict.downloadVerified(
                repo: "ReLift3D/ReLift", revision: Self.revision, file: file, directory: root.appendingPathComponent("c"), repoType: "url",
                pinnedURL: server.url.appendingPathComponent("x/good/resolve/r/weights.bin"))
        }
        // The stand-in redirects to `localhost`, which is not on this client's redirect list.
        await #expect(throws: (any Error).self) {
            _ = try await client(server).downloadVerified(
                repo: "ReLift3D/ReLift", revision: Self.revision, file: file, directory: root.appendingPathComponent("d"), repoType: "url",
                pinnedURL: server.url.appendingPathComponent("api/models/redirect-out"))
        }
        #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent("auth-redirect").path))
    }

    /// Review fix (11 Nov): a pinned GitHub download's failures were worded as Hugging Face's ("Hugging Face answers 404").
    @Test func pinnedDownloadFailuresNameGitHubNotHuggingFace() async throws {
        let root = try FetchTests().temp(); defer { try? FileManager.default.removeItem(at: root) }
        let server = try await StandIn(root: root); defer { server.stop() }
        let file = FetchTests().file()
        let missing = server.url.appendingPathComponent("x/missing/resolve/r/weights.bin")
        do {
            _ = try await client(server).downloadVerified(
                repo: "ReLift3D/ReLift", revision: Self.revision, file: file, directory: root.appendingPathComponent("e"), repoType: "url", pinnedURL: missing)
            Issue.record("a 404 pinned download succeeded")
        } catch let error as HFMissingFileError {
            #expect(error.url == missing.absoluteString)
            let text = error.localizedDescription
            #expect(text.contains("GitHub answers 404") && text.contains(missing.absoluteString) && !text.contains("Hugging Face"), "\(text)")
        }
        // A Hugging Face file keeps its wording.
        #expect(HFMissingFileError(repo: "o/m", revision: Self.revision, path: "a.bin").localizedDescription.contains("Hugging Face answers 404"))
        let forbidden = server.url.appendingPathComponent("x/forbidden/resolve/r/weights.bin")
        do {
            _ = try await client(server).downloadVerified(
                repo: "ReLift3D/ReLift", revision: Self.revision, file: file, directory: root.appendingPathComponent("f"), repoType: "url", pinnedURL: forbidden)
            Issue.record("a 403 pinned download succeeded")
        } catch {
            let text = error.localizedDescription
            #expect(text.contains("GitHub refused the download (HTTP 403)") && !text.contains("Hugging Face"), "\(text)")
        }
    }

    @Test func getPlanCountsAndGetFetchesAURLAsset() async throws {
        let root = try FetchTests().temp(); defer { try? FileManager.default.removeItem(at: root) }
        let server = try await StandIn(root: root); defer { server.stop() }
        let (folder, initial) = try FetchTests().fixture(root)
        var model = initial
        // The folder pins a real GitHub release URL (Get validates it); the client fetches that path from the stand-in, which
        // serves files under its root (`<root>/<repo name>/releases/download/<tag>/<file>`), distinct from the weights.
        let config = Data(String(repeating: "arsenal-release\n", count: 40).utf8)
        let served = root.appendingPathComponent("ReLift/releases/download/v1.0")
        try FileManager.default.createDirectory(at: served, withIntermediateDirectories: true)
        try config.write(to: served.appendingPathComponent("corrector.bin"))
        model.assets = ["corrector"]
        model.asset = [
            AssetSpec(
                id: "corrector", repo: "ReLift3D/ReLift", repoType: "url", revision: Self.revision, files: ["corrector.bin"], licence: .spdx("MIT"),
                sha256: ["corrector.bin": FileDigest.sha256(config)], bytes: ["corrector.bin": Int64(config.count)],
                urls: ["corrector.bin": "https://github.com/ReLift3D/ReLift/releases/download/v1.0/corrector.bin"])
        ]
        var stand = client(server, token: "secret"); stand.pinnedHosts = PinnedURL.hosts; stand.pinnedBase = server.url
        let fetcher = ModelFetcher(support: root.appendingPathComponent("support"), client: stand)
        let plan = try await fetcher.availabilityPlan(model: model, precision: "fp16")
        #expect(plan.networkBytes == Int64(FetchTests.payload.count + config.count))
        let result = try await fetcher.get(model: model, modelDirectory: folder, precision: "fp16")
        let asset = try #require(result.assets["corrector"])
        #expect(try Data(contentsOf: asset.appendingPathComponent("corrector.bin")) == config)
        let after = try await fetcher.availabilityPlan(model: model, precision: "fp16")
        #expect(after.networkBytes == 0)
    }

    /// Real network, opt-in (ARSENAL_REAL_URL_ASSET=1, 77 MB): ReLift's folder in a fresh isolated support folder; get-plan
    /// counts the corrector, and the production client fetches it from GitHub and verifies its sha256 and size.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["ARSENAL_REAL_URL_ASSET"] == "1"))
    func reliftCorrectorDownloadsFromItsPinnedRelease() async throws {
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let model = try ModelManifest.load(repo.appendingPathComponent("models/relift"))
        let corrector = try #require(model.asset?.first { $0.id == "relift-corrector" })
        let root = try FetchTests().temp(); defer { try? FileManager.default.removeItem(at: root) }
        let fetcher = ModelFetcher(support: root.appendingPathComponent("support"), localSources: [])
        let plan = try await fetcher.availabilityPlan(model: model, precision: "fp16")
        #expect(plan.networkContent[corrector.sha256!["released_checkpoint.pt"]!] == 76_634_315)
        let files = try await fetcher.pinnedFiles(corrector.weights)
        let file = try #require(files.first)
        try await fetcher.ensureBlob(file, source: corrector.weights, progress: { _ in })
        #expect(try await fetcher.store.hasBlob(sha256: file.sha256, bytes: file.bytes))
        print("URL asset: \(file.path) \(file.bytes) bytes verified, sha256 \(file.sha256)")
    }
}
