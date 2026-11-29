// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore
import MCP
@testable import ArsenalAPI

/// `arsenal_find` relevance over the shipped catalog: the queries an agent walk-through got wrong (21 Oct) and a few
/// more, each asserting which models lead and which unrelated ones never appear.
@Suite struct MCPSearchTests {
    static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    /// Every shipped catalog model as `arsenal_find` sees it: its manifest's words, tasks, languages, media and operations.
    static let shipped: (entries: [CatalogEntry], operations: [String: [String]]) = {
        let catalog = (try? WireJSON.decode(Data(contentsOf: repo.appendingPathComponent("Resources/catalog/catalog.json")))) ?? [:]
        var entries: [CatalogEntry] = [], operations: [String: [String]] = [:]
        for model in catalog["models"]?.array ?? [] {
            guard let manifest = model["manifest"]?.object, let id = manifest["id"]?.string else { continue }
            var row = ModelRow(id: id, name: manifest["name"]?.string ?? id, kind: manifest["kind"]?.string ?? "", summary: manifest["summary"]?.string ?? "")
            row.purpose = manifest["purpose"]?.string ?? ""
            entries.append(CatalogEntry(row: row, metadata: manifest))
            operations[id] = manifest["op"]?.array?.compactMap { $0["name"]?.string } ?? []
        }
        return (entries, operations)
    }()
    /// Ids of the models a query finds, best first (ties by id).
    func search(_ query: String) -> [String] {
        let scores = MCPSearch.relevant(Self.shipped.entries, operations: Self.shipped.operations, query: query)
        return scores.keys.sorted { scores[$0]! != scores[$1]! ? scores[$0]! > scores[$1]! : $0 < $1 }
    }

    @Test func theShippedCatalogIsLoaded() {
        #expect(Self.shipped.entries.count >= 37 && Self.shipped.operations["index-translate-2b"] == ["translate"])
    }

    @Test(arguments: [
        // (query, models that must lead in any order, models that must not appear), against the 101-model catalog the release
        // task signs from this branch; with the 77-model signed catalog the queries that name this branch's models fail.
        // Withdrawn models (retired-models/) are not in the catalog, so they never lead.
        ("read a scanned invoice", ["chandra-ocr-2", "teleocr"], ["kokoro-82m", "laya-typed-decisions", "birefnet"]),
        ("translate Polish", ["index-translate-2b", "index-translate-9b"], ["birefnet", "parakeet-v3-ultra", "qwen3-asr-0.6b", "qwen3-asr-1.7b", "d1-3b"]),
        (
            "transcribe speech", ["parakeet-v3-ultra", "qwen3-asr-0.6b", "qwen3-asr-1.7b", "moss-transcribe-diarize"],
            ["birefnet", "kokoro-82m", "index-translate-2b", "pyannote-community-1"]
        ),
        ("depth", ["da3metric-large", "depth-anything-v2-small", "da3-small", "moge-3-vitl"], ["birefnet", "trellis2-4b"]),
        ("remove background", ["birefnet"], ["trellis2-4b", "sam-audio-small", "re-use"]),
        ("find a button on screen", ["ui-venus-1.5-2b"], ["rf-detr-nano", "birefnet", "kokoro-82m"]),
        ("separate vocals", ["htdemucs-ft"], ["ace-step-1.5", "yue2-3b", "kokoro-82m", "birefnet"]),
        ("transcribe Japanese", ["qwen3-asr-0.6b", "qwen3-asr-1.7b"], ["parakeet-v3-ultra", "index-translate-2b"]),
        ("clone a voice", ["voxcpm2", "pocket-tts", "qwen3-tts-base"], ["qwen3-tts-voicedesign", "kokoro-82m"]),
        ("restore the treble of an old recording", ["audiosr-basic"], ["birefnet", "kokoro-82m"]),
        ("read this text aloud", ["voxcpm2", "fish-drama-3", "kokoro-82m", "pocket-tts", "qwen3-tts-base", "qwen3-tts-voicedesign"], ["teleocr"]),
        ("search photos", ["tipsv2-l14", "embeddinggemma-2", "lco-embedding-omni-7b", "ovis-vl-embedding-2b"], ["jina-reranker-v3.5", "qwen3-reranker-8b", "harrier-oss-v1-0.6b"]),
        (
            "who spoke when in a meeting", ["diarizen-large-v2", "sortformer-4spk-v2", "moss-transcribe-diarize", "pyannote-community-1", "nemotron-3-diarization"],
            ["birefnet", "kokoro-82m", "smart-turn-v3"]
        ),
        (
            "identify speakers", ["moss-transcribe-diarize", "sortformer-4spk-v2", "diarizen-large-v2", "nemotron-3-diarization", "pyannote-community-1"],
            ["birefnet", "kokoro-82m", "htdemucs-ft"]
        ),
        ("speaker turns in a meeting", ["diarizen-large-v2", "moss-transcribe-diarize", "sortformer-4spk-v2", "pyannote-community-1"], ["birefnet", "kokoro-82m", "smart-turn-v3"]),
        ("turn taking", ["smart-turn-v3"], ["pyannote-community-1", "kokoro-82m", "birefnet"]),
        ("finished speaking", ["smart-turn-v3"], ["pyannote-community-1", "kokoro-82m", "birefnet"]),
        ("isolate vocals", ["inworld-voice-isolator", "melband-roformer-kim", "sam-audio-large", "tiger-dnr", "htdemucs-ft"], ["kokoro-82m", "birefnet", "pyannote-community-1"]),
        ("stems", ["htdemucs-ft"], ["kokoro-82m", "birefnet", "pyannote-community-1"]),
        ("remove a sound", ["htdemucs-ft"], ["re-use", "birefnet", "kokoro-82m"]),
        ("remove the sound from a video", ["inworld-voice-isolator", "tiger-dnr", "htdemucs-ft"], ["re-use", "birefnet", "kokoro-82m"]),
        ("how far", ["da3metric-large", "da3-small", "depth-anything-v2-small", "moge-3-vitl"], ["birefnet", "trellis2-4b", "kokoro-82m"]),
        ("click on a button", ["ui-venus-1.5-2b"], ["rf-detr-nano", "birefnet", "kokoro-82m"]),
        (
            "hero background image", ["flux3-image-klein", "z-image-turbo", "nitrofusion2", "flux2-klein-4b"],
            ["kokoro-82m", "parakeet-v3-ultra", "index-translate-2b"]
        ),
        ("edit a photo", [], ["kokoro-82m", "birefnet"])
    ])
    func goldenQueriesLeadWithWhatTheModelDoes(query: String, lead: [String], absent: [String]) {
        let found = search(query)
        #expect(Set(found.prefix(lead.count)) == Set(lead), "\(query): \(found)")
        for id in absent { #expect(!found.contains(id), "\(query) listed \(id): \(found)") }
    }

    @Test func speakerWordsInAMixedQueryKeepTheDiarizationModels() {
        let found = search("speech emotion speaker identify voice")
        #expect(found.contains("pyannote-community-1") && found.contains("nemotron-3-diarization"), "\(found)")
    }

    @Test func nothingFitsMeansNoModelsNotPadding() {
        // VoxCPM2 steers the emotion of the speech it makes, so it is the one honest fit; nothing recognises emotion.
        #expect(search("speech emotion") == ["voxcpm2"])
        #expect(search("play chess").isEmpty)
        #expect(search("").isEmpty && search("the a of").isEmpty)
    }

    @Test func wordsMeetOnlyAsTheSameWord() {
        #expect(MCPSearch.similar("translation", "translate") && MCPSearch.similar("transcribe", "transcription") && MCPSearch.similar("removal", "remove"))
        #expect(!MCPSearch.similar("translate", "transparent") && !MCPSearch.similar("transcribe", "translate") && !MCPSearch.similar("speech", "speed"))
        #expect(MCPSearch.parse("Speech to text in Polish") == .init(specific: ["transcribe", "polish"], generic: []))
        #expect(MCPSearch.parse("read the text aloud") == .init(specific: ["speak"], generic: ["text"]))
    }

    @Test func taskAndLanguageFiltersAcceptNamesAndCodes() {
        #expect(MCPSearch.languageCode("Polish") == "pl" && MCPSearch.languageCode("pl-PL") == "pl" && MCPSearch.languageCode(" PL ") == "pl")
        #expect(MCPSearch.languageFit(["mul"], code: "pl") == .multilingual && MCPSearch.languageFit(["en", "pl"], code: "pl") == .exact)
        #expect(MCPSearch.languageFit(["und"], code: "pl") == .none && MCPSearch.languageFit(["en-US"], code: "en") == .exact)
        let byID = Dictionary(uniqueKeysWithValues: Self.shipped.entries.map { ($0.id, $0) })
        func fits(_ id: String, _ task: String) -> Bool { MCPSearch.matches(byID[id]!, operations: Self.shipped.operations[id] ?? [], task: task) }
        for (id, task) in [
            ("index-translate-2b", "translate"), ("index-translate-2b", "translation"), ("parakeet-v3-ultra", "speech-to-text"), ("parakeet-v3-ultra", "transcription"),
            ("teleocr", "ocr"), ("teleocr", "read_document"), ("moge-3-vitl", "depth"), ("birefnet", "background removal"), ("birefnet", "remove_background"),
            ("flux2-klein-4b", "image"), ("flux2-klein-4b", "images"), ("kokoro-82m", "text-to-speech"), ("kokoro-82m", "speak"), ("seedvr2-3b", "upscale"),
            ("htdemucs-ft", "separate vocals"), ("ddcolor-modelscope", "colorize"), ("ddcolor-modelscope", "colourise"),
            ("big-lama", "inpaint"), ("big-lama", "erase")
        ] {
            #expect(fits(id, task), "\(id) should match task \(task)")
        }
        for (id, task) in [
            ("parakeet-v3-ultra", "translate"), ("birefnet", "translate"), ("kokoro-82m", "ocr"), ("index-translate-2b", "transcribe"),
            ("big-lama", "remove background"), ("ddcolor-modelscope", "upscale")
        ] {
            #expect(!fits(id, task), "\(id) should not match task \(task)")
        }
    }

    /// Multi-view reconstruction (Solv3R's `reconstruct`) and one-picture 3D (`image_to_3d`) both answer "3d"; "point
    /// cloud" in two words reaches reconstruction. Constructed entries: the signed catalog may not list Solv3R yet.
    @Test func threeDAndPointCloudReachReconstruction() {
        func entry(_ id: String, _ kind: String, _ purpose: String) -> CatalogEntry {
            var row = ModelRow(id: id, name: id, kind: kind, summary: purpose)
            row.purpose = purpose
            return CatalogEntry(row: row, metadata: ["id": .string(id), "kind": .string(kind)])
        }
        let entries = [
            entry("solv3r", "geometry", "Photos of a scene to cameras and 3D"), entry("idol", "geometry", "One picture to a 3D splat"),
            entry("birefnet", "images", "Remove the background")
        ]
        let operations = ["solv3r": ["reconstruct"], "idol": ["image_to_3d"], "birefnet": ["remove_background"]]
        #expect(MCPSearch.parse("point cloud from photos").specific == ["pointcloud"])
        for query in ["point cloud", "point clouds from my photos", "photogrammetry"] {
            let found = MCPSearch.relevant(entries, operations: operations, query: query)
            #expect(found["solv3r"] != nil && found["birefnet"] == nil, "\(query): \(found)")
        }
        let threeD = MCPSearch.relevant(entries, operations: operations, query: "3d")
        #expect(threeD["solv3r"] != nil && threeD["idol"] != nil && threeD["birefnet"] == nil, "\(threeD)")
    }

    /// LTX-2.5 Fast (the first video kind) answers text-to-video and image-to-video words and tasks, and stays out of
    /// upscaling, frame interpolation and image generation. Constructed entries: the signed catalog lists it from the
    /// next release.
    @Test func videoGenerationWordsAndTasksReachLTX() {
        func entry(_ id: String, _ kind: String, _ purpose: String, tasks: [String]) -> CatalogEntry {
            var row = ModelRow(id: id, name: id, kind: kind, summary: purpose)
            row.purpose = purpose
            return CatalogEntry(row: row, metadata: ["id": .string(id), "kind": .string(kind), "tasks": .array(tasks.map { .string($0) })])
        }
        let entries = [
            entry("ltx-2.5-fast", "video", "Video with sound from text or an image", tasks: ["generate_video", "text_to_video", "image_to_video"]),
            entry("flashvsr-v1.1", "restoration", "Video super-resolution", tasks: ["upscale_video"]),
            entry("rife", "restoration", "Frame interpolation", tasks: ["interpolate_video"]),
            entry("flux2-klein-4b", "images", "Image generation", tasks: ["text-to-image"])
        ]
        let operations = [
            "ltx-2.5-fast": ["generate_video", "image_to_video"], "flashvsr-v1.1": ["upscale_video"], "rife": ["interpolate_video"], "flux2-klein-4b": ["generate"]
        ]
        for query in ["text to video", "make a movie with sound", "image to video", "animate this photo", "generate a short film clip"] {
            let found = MCPSearch.relevant(entries, operations: operations, query: query)
            #expect(found["ltx-2.5-fast"] != nil && found["flashvsr-v1.1"] == nil && found["rife"] == nil && found["flux2-klein-4b"] == nil, "\(query): \(found)")
        }
        for task in ["text-to-video", "text_to_video", "generate_video", "image_to_video", "video"] {
            #expect(MCPSearch.matches(entries[0], operations: operations["ltx-2.5-fast"]!, task: task), "\(task)")
            #expect(!MCPSearch.matches(entries[3], operations: operations["flux2-klein-4b"]!, task: task) || task == "video", "\(task)")
        }
        #expect(!MCPSearch.matches(entries[1], operations: operations["flashvsr-v1.1"]!, task: "text-to-video"))
    }

    /// HairDeck's `image_to_hair` answers hair and avatar words and "3d", and stays out of plain background removal.
    /// Constructed entries: the signed catalog may not list HairDeck yet.
    @Test func hairAndAvatarWordsReachHairCards() {
        func entry(_ id: String, _ kind: String, _ purpose: String) -> CatalogEntry {
            var row = ModelRow(id: id, name: id, kind: kind, summary: purpose)
            row.purpose = purpose
            return CatalogEntry(row: row, metadata: ["id": .string(id), "kind": .string(kind)])
        }
        let entries = [
            entry("hairdeck", "geometry", "One character picture to rigged 3D hair"), entry("idol", "geometry", "One picture to a 3D splat"),
            entry("birefnet", "images", "Remove the background")
        ]
        let operations = ["hairdeck": ["image_to_hair"], "idol": ["image_to_3d"], "birefnet": ["remove_background"]]
        for query in ["3d hair from a drawing", "hairstyle for my vrm avatar", "vtuber hair"] {
            let found = MCPSearch.relevant(entries, operations: operations, query: query)
            #expect(found["hairdeck"] != nil && found["birefnet"] == nil, "\(query): \(found)")
        }
        #expect(MCPSearch.relevant(entries, operations: operations, query: "remove the background")["hairdeck"] == nil)
    }

    /// "Isolate voice" reaches voice isolation, not speech synthesis; "remove background noise" reaches denoisers, not
    /// image background removal. Constructed entries: the signed catalog may not list the Inworld Voice Isolator yet.
    @Test func voiceIsolationAndBackgroundNoiseReachTheIsolator() {
        func entry(_ id: String, _ kind: String, _ purpose: String, tasks: [String] = []) -> CatalogEntry {
            var row = ModelRow(id: id, name: id, kind: kind, summary: purpose)
            row.purpose = purpose
            return CatalogEntry(row: row, metadata: ["id": .string(id), "kind": .string(kind), "tasks": .array(tasks.map { .string($0) })])
        }
        let entries = [
            entry("inworld-voice-isolator", "audio", "Isolate the voice from noise and music", tasks: ["audio-to-audio", "denoise", "voice-isolation"]),
            entry("kokoro-82m", "voices", "Speak text aloud"), entry("birefnet", "images", "Remove the background"),
            entry("mossformer2-se-48k", "enhancement", "Speech denoising at 48 kHz", tasks: ["audio-to-audio", "denoise"])
        ]
        let operations = [
            "inworld-voice-isolator": ["separate_audio"], "kokoro-82m": ["speak", "voices"], "birefnet": ["remove_background"], "mossformer2-se-48k": ["enhance"]
        ]
        for query in ["isolate voice", "isolate the voice from this video", "voice isolation"] {
            let found = MCPSearch.relevant(entries, operations: operations, query: query)
            #expect(found["inworld-voice-isolator"] != nil && found["kokoro-82m"] == nil && found["birefnet"] == nil, "\(query): \(found)")
        }
        for query in ["remove background noise", "remove the background noise from my recording"] {
            let found = MCPSearch.relevant(entries, operations: operations, query: query)
            #expect(found["inworld-voice-isolator"] != nil && found["mossformer2-se-48k"] != nil && found["birefnet"] == nil, "\(query): \(found)")
        }
        #expect(MCPSearch.relevant(entries, operations: operations, query: "remove the background")["birefnet"] != nil)
    }

    @Test func findFiltersByTaskAndLanguageAndSaysWhenNothingFits() async throws {
        func op(_ name: String) -> ModelOperation { ModelOperation(name: name, title: name, inputSchema: ["type": "object"], output: "json", stream: false) }
        var translator = ModelRow(id: "translator", name: "Translator", kind: "chat", precisions: ["fp16"], selectedPrecision: "fp16", downloadBytes: ["fp16": 1_000_000_000])
        translator.purpose = "Translate with glossary and style"
        var listener = ModelRow(id: "listener", name: "Listener", kind: "audio", precisions: ["fp16"], selectedPrecision: "fp16", downloadBytes: ["fp16": 1_000_000_000])
        listener.purpose = "Speech transcription"
        let h = try await MCPHarness(
            rows: [translator, listener],
            metadata: ["translator": ["tasks": ["translate"], "languages": ["mul"]], "listener": ["tasks": ["transcribe"], "languages": ["en", "pl"]]],
            operations: ["translator": [op("translate")], "listener": [op("transcribe")]])
        defer { Task { await h.close() } }
        for language in ["pl", "Polish", "pl-PL"] {
            let text = try await h.text("find", ["task": "translate", "language": .string(language)])
            #expect(text.hasPrefix("1 model for task \"translate\" in language \"\(language)\"") && text.contains("• translator — "), "\(text)")
        }
        let listed = try await h.text("find", ["language": "pl"])
        let first = try #require(listed.range(of: "• listener")), second = try #require(listed.range(of: "• translator"))
        #expect(first.lowerBound < second.lowerBound, "a model declaring Polish comes before a multilingual one: \(listed)")
        #expect(!(try await h.text("find", ["task": "translate", "language": "ja"])).contains("listener"))
        #expect(try await h.text("find", ["task": "speech to text"]).contains("• listener"))
        let none = try await h.text("find", ["query": "speech emotion"])
        #expect(none == "No model for \"speech emotion\". Try other words, or \(MCPNames.prefix)find() with no arguments for every model.", "\(none)")
        let polish = try await h.text("find", ["query": "translate Polish"])
        #expect(polish.hasPrefix("1 model for \"translate Polish\"") && !polish.contains("listener"), "\(polish)")
    }
}
