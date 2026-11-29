// SPDX-License-Identifier: MIT
import Foundation
import ArsenalCore

// Stub catalog for the stub service, stub renders and tests: a fixed set of models (ids, sizes, licences and precisions
// shaped like models/), in the states the stub renders cover. Figures are placeholders shaped like the results
// files, never measurements; the report's renders come from the real catalog (`Arsenal --render-real`, real-*.png).

enum Fixtures {
    enum Scene: String, CaseIterable {
        case firstLaunch = "first-launch", downloading, deriving, loaded, reload = "reload-preview", failed = "get-failed"
        case badges, measured
        case localCopy = "local-copy", verifying = "verifying-local-copy", retention = "source-removed"
    }

    /// The stub's fixed kinds (never read from disk, so stub rows and tests do not depend on the checkout).
    static var kinds: [KindSpec] { fallbackKinds }
    static let fallbackKinds: [KindSpec] = [
        KindSpec(
            id: "voices", title: "Voices", order: 0,
            columns: [
                KindColumn(id: "speed", title: "Speed", unit: "×"), KindColumn(id: "first_audio", title: "First audio", unit: "s"),
                KindColumn(id: "roundtrip_wer", title: "Round-trip WER", unit: "%"), KindColumn(id: "peak_ram", title: "Peak RAM", unit: "GB")
            ]),
        KindSpec(
            id: "decisions", title: "Decisions", order: 1,
            columns: [
                KindColumn(id: "accuracy", title: "Accuracy", unit: "%"), KindColumn(id: "latency", title: "Latency", unit: "ms"),
                KindColumn(id: "peak_ram", title: "Peak RAM", unit: "GB")
            ]),
        KindSpec(
            id: "images", title: "Images", order: 2,
            columns: [
                KindColumn(id: "seconds_per_image", title: "Seconds per image", unit: "s"), KindColumn(id: "peak_ram", title: "Peak RAM", unit: "GB")
            ]),
        KindSpec(
            id: "chat", title: "Chat", order: 3,
            columns: [
                KindColumn(id: "context", title: "Context", unit: "tokens"), KindColumn(id: "tokens_per_s", title: "Tokens/s", unit: "tokens/s"),
                KindColumn(id: "first_token", title: "First token", unit: "s"), KindColumn(id: "peak_ram", title: "Peak RAM", unit: "GB")
            ])
    ]

    private static func row(
        _ id: String, _ name: String, _ kind: String, _ params: String, _ licence: String, _ precisions: [String], size: Int64,
        badge: ModelBadge, metrics: JSONObject, summary: String, runner: String = "native", publisher: String = "", released: Int? = nil,
        commercial: Bool = true, fastExact: Bool? = nil
    ) -> ModelRow {
        var row = ModelRow(
            id: id, name: name, kind: kind, params: params, licence: licence, precisions: precisions, selectedPrecision: precisions[0],
            fast: true, runner: runner, badge: badge, metrics: metrics, sizeBytes: size, summary: summary,
            verification: badge == .unverified ? "Not tried on this Mac yet" : badge.rawValue, publisher: publisher, released: released,
            commercial: commercial, runnerLanguage: "swift", fastExact: fastExact ?? (runner == "native"))
        row.purpose = purpose(id, kind)
        return row
    }

    /// What each catalog model's folder declares as its `purpose`; another fixture's from its kind, as Arsenal derives it.
    static let purposes: [String: String] = [
        "birefnet": "Background removal",
        "breeze-tts-2": "Bilingual speech, cloning and design",
        "d1-3b": "Text and image decisions",
        "flux2-klein-4b": "Image generation",
        "kokoro-82m": "Fast English speech",
        "laya-english": "English decisions",
        "laya-multilingual": "Decisions in 100+ languages",
        "laya-typed-decisions": "Typed workflow decisions",
        "pocket-tts": "Streaming speech, voice cloning",
        "qwen3-tts-base": "Speech in 10 languages, voice cloning",
        "qwen3-tts-voicedesign": "Speech in 10 languages, voice design",
        "qwen3.8-27b": "General text chat, long context",
        "re-use": "Speech cleanup",
        "stable-audio-3-medium": "Sound and music generation",
        "stable-audio-3-small-sfx": "Sound effects",
        "von-1.1": "Option scoring, order-sensitive",
        "von-1.2": "Option scoring, order-independent"
    ]
    static func purpose(_ id: String, _ kind: String) -> String {
        let known = ["voices", "sound", "enhancement", "decisions", "images", "chat"].contains(kind)
        return purposes[id] ?? ModelPurpose.derive(kind: kind, operations: known ? StubModelsService.kindOperations(kind) : [])
    }

    /// One model per kind as a first launch sees it: nothing on this Mac.
    /// Figures set by the scenes below are stub placeholders for state coverage only (stub-*.png), never shown as real.
    static let base: [ModelRow] = [
        row(
            "kokoro-82m", "Kokoro 82M", "voices", "82M", "Apache-2.0", ["fp16", "int8"], size: 341_742_463, badge: .unverified,
            metrics: [:], summary: "Fast preset-voice reader; the default for spoken replies.", publisher: "Hexgrad", released: 2025),
        row(
            "flux2-klein-4b", "FLUX.2 Klein 4B", "images", "4B", "Apache-2.0", ["bf16"], size: 15_980_140_843, badge: .unverified,
            metrics: [:], summary: "Text-to-image in four steps.", runner: "mflux", publisher: "Black Forest Labs", released: 2026),
        row(
            "qwen3.8-27b", "Qwen3.8 27B", "chat", "27B", "Apache-2.0", ["bf16", "int8", "int4"], size: 54_000_000_000, badge: .unverified,
            metrics: ["context": 32_768, "native_context": 262_144], summary: "General chat and instructions.", publisher: "Alibaba Qwen", released: 2026, fastExact: false)
    ]

    static let stubVoiceFigures: JSONObject = ["speed": "42.0×", "first_audio": "61 ms", "roundtrip_wer": "1.9%", "peak_ram": "0.4 GB"]

    static func rows(_ scene: Scene) -> [ModelRow] {
        var rows = base
        func set(_ id: String, _ change: (inout ModelRow) -> Void) {
            if let i = rows.firstIndex(where: { $0.id == id }) { change(&rows[i]) }
        }
        func ready(_ id: String, _ precisions: [String]) { set(id) { r in for p in precisions { r.states[p] = PrecisionState(state: .ready) } } }
        func loaded(_ id: String, _ p: String, fast: Bool = true) {
            set(id) { r in
                r.states[p] = PrecisionState(state: .loaded); r.selectedPrecision = p; r.fast = fast
            }
        }
        switch scene {
        case .firstLaunch: break
        case .downloading:
            set("flux2-klein-4b") { r in
                r.states["bf16"] = PrecisionState(state: .downloading, progress: 0.23, bytes: 3_675_000_000, totalBytes: 15_980_140_843)
            }
        case .deriving:
            set("kokoro-82m") { r in
                r.states["fp16"] = PrecisionState(state: .ready)
                r.states["int8"] = PrecisionState(state: .deriving); r.selectedPrecision = "int8"
            }
        case .loaded, .reload, .measured:
            ready("kokoro-82m", ["fp16", "int8"]); loaded("kokoro-82m", "fp16")
            ready("flux2-klein-4b", ["bf16"])
            ready("qwen3.8-27b", ["bf16", "int4"]); loaded("qwen3.8-27b", "int4", fast: false)
            if scene == .measured {
                set("kokoro-82m") { r in
                    r.badge = .measured; r.verification = "Measured"; r.metrics = stubVoiceFigures
                }
            }
        case .failed:
            set("flux2-klein-4b") { r in
                r.states["bf16"] = PrecisionState(
                    state: .failed, error: "Get failed: Hugging Face stopped sending data for 2 minutes. Get resumes from 6.1 GB.")
            }
        case .badges:
            // One of each: a quick check under gpulock (lighter, no badge), another chip's estimate (~), Unverified.
            set("kokoro-82m") { r in
                r.metrics = stubVoiceFigures; r.verification = "quick check"
                r.quickMetrics = ["speed": true, "first_audio": true, "roundtrip_wer": true, "peak_ram": true]
                r.states["fp16"] = PrecisionState(state: .ready)
            }
            set("flux2-klein-4b") { r in
                r.badge = .otherChip; r.verification = r.badge.rawValue
                r.metrics = ["seconds_per_image": "4.1 s \u{00b7} 1024\u{00d7}1024", "peak_ram": "13.2 GB"]
            }
        case .localCopy:
            // The vendor files are already on this Mac (another app's folder): Get imports them, nothing to download.
            set("qwen3.8-27b") { r in
                for p in r.precisions { r.downloadBytes[p] = 0; r.localCopyBytes[p] = 55_600_000_000 }
            }
        case .verifying:
            set("qwen3.8-27b") { r in
                r.localCopyBytes["bf16"] = 55_600_000_000; r.downloadBytes["bf16"] = 0
                r.states["bf16"] = PrecisionState(
                    state: .downloading, progress: 0.41, bytes: 22_800_000_000, totalBytes: 55_600_000_000, phase: "verifyingLocalCopy")
            }
        case .retention:
            // int4 made, then the 16-bit source released (docs/MODEL-FOLDER.md): a Get of bf16 or int8 downloads it again.
            ready("kokoro-82m", ["fp16"])
            set("qwen3.8-27b") { r in
                r.states["int4"] = PrecisionState(state: .ready); r.selectedPrecision = "int4"
                r.states["bf16"] = PrecisionState(state: .notInstalled, phase: PrecisionState.sourceRemovedPhase)
                r.downloadBytes = ["bf16": 55_600_000_000, "int8": 55_600_000_000, "int4": 0]
                r.retentionNote = "16-bit source removed to save 55.6 GB; Get re-downloads it"
            }
        }
        return rows
    }
}
