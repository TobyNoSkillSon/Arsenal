// SPDX-License-Identifier: MIT
import ArsenalCore
import Foundation

@testable import Arsenal

// Figure scenes for table tests and renders (moved out of the shipped stub: no app code reads them).
extension Fixtures {
    // The unified table: one row per state the Speed and Peak memory cells and the precision control show.
    // Placeholder figures shaped like the schema-2 results, for renders and tests only.

    /// A local kind, so the generic path (a folder's own figures) is covered next to the built-in kinds.
    static let videoKind = KindSpec(
        id: "video", title: "Video", order: 6, columns: [KindColumn(id: "speed", title: "Speed", unit: "s"), KindColumn(id: "peak_ram", title: "Peak RAM", unit: "GB")],
        icon: "film")
    static var figureKinds: [KindSpec] { kinds + [videoKind] }

    static let figureDate = "2026-10-09T14:00:00Z"
    /// One precision's set: the kind's speed figure and peak memory (nil: not measured), with extras for the hover.
    static func stats(
        _ kind: ModelStatKind, _ dtype: String, runner: String = "native", speed: Double? = nil, memory: Double? = nil, state: StatState = .quickCheck,
        chip: String = "m5-max", extras: [StatMetric: Double] = [:], unavailable: String? = nil, memoryState: StatState? = nil, basis: String? = nil,
        quality: Bool? = nil
    ) -> PrecisionStatSet {
        var set = PrecisionStatSet(kind: kind, dtype: dtype, runner: runner, unavailableReason: unavailable)
        set.qualityCheckPassed = quality
        guard unavailable == nil else { return set }
        func value(_ v: Double, _ s: StatState) -> StatValue {
            StatValue(
                state: s, value: v,
                provenance: StatProvenance(chip: chip, date: figureDate, method: s == .quickCheck ? "quick check" : "schema-2 harness", gpuCores: 40),
                basis: s == .derived ? basis : nil)
        }
        if let speed { set.set(TableFigures.speedMetric(kind), value(speed, state)) }
        if let memory { set.set(.peakMemoryGB, value(memory, memoryState ?? state)) }
        for (metric, v) in extras { set.set(metric, value(v, state)) }
        return set
    }

    static func figureRows() -> [ModelRow] {
        func row(_ id: String, _ name: String, _ kind: String, _ params: String, _ precisions: [String], size: Int64 = 1_000_000_000) -> ModelRow {
            var row = ModelRow(
                id: id, name: name, kind: kind, params: params, licence: "Apache-2.0", precisions: precisions, selectedPrecision: precisions[0], fast: true,
                sizeBytes: size, summary: "", publisher: "", fastExact: false)
            row.purpose = purpose(id, kind)
            return row
        }
        func ready(_ r: inout ModelRow) { for p in r.precisions { r.states[p] = PrecisionState(state: .ready) } }

        // Decisions, loaded at int8 (gold), custom kernels (bolt); int8 measured faster than fp16; int4 not measured.
        var laya = row("laya-multilingual", "Laya Multilingual", "decisions", "322M", ["fp16", "int8", "int4"], size: 644_000_000)
        ready(&laya); laya.states["int8"] = PrecisionState(state: .loaded); laya.selectedPrecision = "int8"; laya.hasFastKernels = true
        // int8 passed its quality check; int4 offered, its check not run yet: the int4 cell's triangle.
        laya.precisionStats = [
            "fp16": stats(.decisions, "fp16", speed: 8.1, memory: 1.27, state: .measured, extras: [.batchedDecisionsPerSecond: 1070]),
            "int8": stats(.decisions, "int8", speed: 6.0, memory: 0.74, state: .measured, extras: [.batchedDecisionsPerSecond: 1390], quality: true),
            "int4": stats(
                .decisions, "int4", memory: 0.52, memoryState: .derived,
                basis: "From the fp16 peak: 1.27 GB − 0.64 GB fp16 weights + 0.18 GB int4 weights")
        ]
        // Decisions, as its manifest declares (int4-everywhere): bf16 and int4, no int8; int4 not quality-checked yet.
        var d1 = row("d1-3b", "d1 \u{00b7} 3B", "decisions", "3.12B", ["bf16", "int4"], size: 6_240_000_000)
        ready(&d1)
        d1.precisionStats = ["bf16": stats(.decisions, "bf16", speed: 17.9, memory: 6.03, extras: [.batchedDecisionsPerSecond: 280])]
        // Images, loaded at bf16; int8 passed its quality check, int4 is offered with its failed check flagged.
        var flux = row("flux2-klein-4b", "FLUX.2 Klein 4B", "images", "4B", ["bf16", "int8", "int4"], size: 15_980_140_843)
        ready(&flux); flux.states["bf16"] = PrecisionState(state: .loaded)
        flux.precisionStats = [
            "bf16": stats(.images, "bf16", speed: 1.07, memory: 15.92),
            "int8": stats(.images, "int8", speed: 1.12, memory: 9.6, quality: true),
            "int4": stats(.images, "int4", memory: 9.08, quality: false)
        ]
        // Voices, loaded at fp16 with int8 chosen (Reload pending): int8 slower than fp16.
        var kokoro = row("kokoro-82m", "Kokoro 82M", "voices", "82M", ["fp16", "int8", "int4"], size: 164_000_000)
        ready(&kokoro); kokoro.states["fp16"] = PrecisionState(state: .loaded); kokoro.selectedPrecision = "int8"
        kokoro.precisionStats = [
            "fp16": stats(.voices, "fp16", speed: 1 / 46.8, memory: 0.82, state: .measured, extras: [.firstAudioSeconds: 0.088]),
            "int8": stats(.voices, "int8", speed: 1 / 39.0, memory: 0.61, state: .measured, extras: [.firstAudioSeconds: 0.094]),
            "int4": stats(.voices, "int4", speed: 1 / 46.5, memory: 0.52, state: .measured, quality: true)
        ]
        // Sound, on this Mac, nothing measured: two triangles.
        var audio = row("stable-audio-3-medium", "Stable Audio 3 Medium", "sound", "1.45B", ["fp16", "int8", "int4"], size: 5_800_000_000)
        ready(&audio)
        audio.precisionStats = ["int4": stats(.sound, "int4", quality: false)]
        // Enhancement, not on this Mac (Get): speed measured, memory not.
        var reuse = row("re-use", "RE-USE", "enhancement", "9.6M", ["fp16", "int8", "int4"], size: 38_000_000)
        reuse.precisionStats = ["fp16": stats(.enhancement, "fp16", speed: 1 / 212)]
        // Chat, a model the user added (no chat model ships).
        var chat = row("my-chat-4b", "My Chat 4B", "chat", "4B", ["bf16", "int8", "int4"], size: 8_000_000_000)
        ready(&chat); chat.local = true
        // int4 chosen, its quality not checked: the triangle on the gold cell.
        chat.selectedPrecision = "int4"
        chat.precisionStats = [
            "bf16": stats(.chat, "bf16", speed: 38.2, memory: 9.1, extras: [.firstTokenSeconds: 0.21]),
            "int4": stats(.chat, "int4", speed: 96.4, memory: 3.2)
        ]
        // A local kind: the folder's own figures.
        var video = row("my-video-5b", "My Video 5B", "video", "5B", ["bf16"], size: 10_000_000_000)
        ready(&video); video.local = true; video.badge = .measured
        video.metrics = ["speed": "38 s \u{00b7} 720p, 5 s clip", "peak_ram": .number(21.4)]
        // Background removal: its 16-bit release only so far, not measured (triangles), not loaded.
        var birefnet = row("birefnet", "BiRefNet", "images", "220M", ["fp16"], size: 444_473_596)
        ready(&birefnet); birefnet.tools = ["background"]
        return [laya, d1, flux, birefnet, kokoro, audio, reuse, chat, video]
    }
    /// A table as a user has it (A user has 5–7 models): seven models in five kinds from the figure rows, BiRefNet beside
    /// FLUX under Images.
    static func realisticRows() -> [ModelRow] {
        let ids: Set = ["laya-multilingual", "d1-3b", "flux2-klein-4b", "birefnet", "kokoro-82m", "stable-audio-3-medium", "re-use"]
        return figureRows().filter { ids.contains($0.id) }
    }
}
