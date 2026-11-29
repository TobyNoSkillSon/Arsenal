// SPDX-License-Identifier: MIT
import Foundation
import IntegrationKit
import MLX
import ModelPrecision
import ArsenalWire
import Testing
@testable import GeometryWorker
@testable import MLXHairDeck

/// HairDeck without inference: the released checkpoints' names against the graph, the card post-processing against
/// upstream's own numbers (HairDeckMeshFixture), chain decoding, the crop rule, the hair / face selection of the
/// preprocessing preset, the GLB container and request limits.
@Suite struct HairDeckTests {
    static func header(_ file: String) -> [(String, [Int])] {
        HairDeckHeaderFixture.files[file]!.split(separator: "\n").map { line in
            let parts = line.split(separator: " ")
            return (String(parts[0]), parts[1].split(separator: "x").map { Int($0)! })
        }
    }
    static var maps: [(String, (String) -> String?)] {
        [
            (HairDeckWeights.imageModel, HairDeckWeights.image), (HairDeckWeights.colorModel, HairDeckWeights.color),
            (HairDeckWeights.chainModel, HairDeckWeights.chain), (HairDeckWeights.cardVAE, HairDeckWeights.vae)
        ]
    }

    /// Every released tensor maps to one distinct name or is one of the known unused ones.
    @Test func everyCheckpointTensorMapsToADistinctName() {
        for (file, map) in Self.maps {
            let entries = Self.header(file)
            #expect(entries.count == HairDeckWeights.tensorCounts[file], "\(file)")
            let names = entries.compactMap { map($0.0) }
            #expect(Set(names).count == names.count, "\(file) maps two tensors to one name")
            let dropped = entries.filter { map($0.0) == nil }.map(\.0)
            switch file {
            case HairDeckWeights.chainModel:
                #expect(
                    Set(dropped) == [
                        "cond_norm.weight", "cond_norm.bias", "cond_proj.weight", "cond_proj.bias", "head_norm.weight", "head_norm.bias", "head_proj.weight", "head_proj.bias"
                    ])
            case HairDeckWeights.cardVAE:
                #expect(dropped.count == 54 && dropped.allSatisfy { $0.hasPrefix("enc.") || ["cls", "pe_enc"].contains($0) || $0.hasPrefix("inp.") || $0.hasPrefix("to_z.") })
            default: #expect(dropped.isEmpty, "\(file) drops \(dropped)")
            }
        }
        #expect(HairDeckWeights.image("blocks.3.mlp.2.weight") == "blocks.3.mlp.fc2.weight")
        #expect(HairDeckWeights.image("t_mlp.0.bias") == "t_mlp.fc1.bias")
        #expect(HairDeckWeights.image("ctx_pos") == "cond_pos")
        #expect(HairDeckWeights.color("dit.ctx_pos") == "dit.cond_pos")
        #expect(HairDeckWeights.color("dit.pool_mlp.2.weight") == "dit.pool_mlp.fc2.weight")
        #expect(HairDeckWeights.chain("card_proj.weight") == "cond_proj.weight")
        #expect(HairDeckWeights.chain("card_pos") == "cond_pos")
        #expect(HairDeckWeights.vae("dec.blocks.1.mlp.0.weight") == "blocks.1.mlp.fc1.weight")
        #expect(HairDeckWeights.vae("n_head.2.bias") == "n_head.fc2.bias")
        #expect(HairDeckWeights.vae("enc.layers.0.linear1.weight") == nil)
    }

    /// The graph's parameters receive exactly the mapped tensors with their shapes (building modules needs the Metal
    /// library, hence heavy; nothing is evaluated).
    @Test(.heavy, .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] != nil))
    func everyMappedTensorLandsOnTheGraphWithItsShape() {
        NativeRuntime.prepare()
        let graphs: [String: [String: [Int]]] = [
            HairDeckWeights.imageModel: HairDeckSetDiT(.image, condition: .image).parameters().flattened().reduce(into: [:]) { $0[$1.0] = $1.1.shape },
            HairDeckWeights.colorModel: HairDeckColorDiT(.image).parameters().flattened().reduce(into: [:]) { $0[$1.0] = $1.1.shape },
            HairDeckWeights.chainModel: HairDeckSetDiT(.chain, condition: .chain).parameters().flattened().reduce(into: [:]) { $0[$1.0] = $1.1.shape },
            HairDeckWeights.cardVAE: HairDeckCardDecoder(.released).parameters().flattened().reduce(into: [:]) { $0[$1.0] = $1.1.shape }
        ]
        for (file, map) in Self.maps {
            let graph = graphs[file]!
            var mapped: [String: [Int]] = [:]
            for (key, shape) in Self.header(file) { if let name = map(key) { mapped[name] = shape } }
            #expect(Set(mapped.keys) == Set(graph.keys), "\(file): \(Set(graph.keys).symmetricDifference(mapped.keys).sorted().prefix(6))")
            for (name, shape) in mapped { #expect(graph[name] == shape, "\(file) \(name): \(shape) vs \(graph[name] ?? [])") }
        }
        let dino = HairDeckDINOv3(.released).parameters().flattened()
        #expect(dino.count == 4 + 24 * 17 + 2) // cls, registers, patch kernel and bias; 17 per layer; the final norm
    }

    static func close(_ a: [Double], _ b: [Double], _ tolerance: Double) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= tolerance }
    }

    /// The Bishop-frame mesher, UVs and colours along a card reproduce upstream's numbers (square, triangle, 4 points).
    @Test func cardMeshMatchesUpstream() {
        for (k, c) in HairDeckMeshFixture.cards.enumerated() {
            let card = HairDeckCard(points: c.points, shape: c.shape)
            let v = HairDeckCards.vertices(card).flatMap { $0 }
            #expect(Self.close(v, HairDeckMeshFixture.vertices[k], 1e-12), "card \(k) vertices")
            #expect(HairDeckCards.ringFaces(c.points.count).count == HairDeckMeshFixture.faceCounts[k])
        }
        let card = HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)
        #expect(Self.close(HairDeckCards.uv(card).flatMap { $0 }, HairDeckMeshFixture.uv0, 1e-12))
        #expect(Self.close(HairDeckCards.vertexColors(card, colors: HairDeckMeshFixture.colors).flatMap { $0 }, HairDeckMeshFixture.vertexColors0, 1e-12))
        for (lab, rgb) in zip(HairDeckMeshFixture.lab, HairDeckMeshFixture.srgb) {
            #expect(Self.close(HairDeckCards.labToSRGB(lab), rgb, 1e-6), "\(lab)")
        }
    }

    @Test func tokensCleanSignAndAssemble() {
        let tok = HairDeckTokenizer(rootMu: [0, 0.5, 0], rootSd: [0.1, 0.1, 0.1], latentMu: [0, 0], latentSd: [1, 2])
        #expect(tok.dim == 10 && tok.nrmStart == 5 && tok.clsIndex == 8 && tok.existIndex == 9)
        let rows: [[Double]] = [
            [1, 0, 0, 0.5, 0.5, 2, 0, 0, 0, 0.3], // exists, class 0 -> +1, normal points away from the mean root
            [-1, 0, 0, 0.1, 0.1, 0, 3, 4, -0.2, 0.9],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, -0.1] // empty slot
        ]
        let clean = tok.clean(rows)
        #expect(clean[2] == [0, 0, 0, 0, 0, 0, 0, 0, 0, -1])
        #expect(clean[0][5...] == [1, 0, 0, 1, 1] && clean[1][5...] == [0, 0.6, 0.8, -1, 1])
        let signed = tok.signNormals(clean)
        #expect(signed[0][5...7] == [1, 0, 0]) // root x 0.1 vs mean 0: +x points away from the mean
        #expect(signed[1][5...7] == [0, 0.6, 0.8]) // dot is 0 with the mean offset along x only: kept
        let norm = HairDeckCards.Norm(mu: [0, 0, 0, 0.01, 0.005], sd: [1, 1, 1, 0.01, 0.01])
        let feature: [Float] = [0, 0, 0, 0, 0, 0.1, 0, 0, -2, 1, 0.2, 0, 0, 0, 0] + [Float](repeating: 0, count: 5)
        let cards = HairDeckCards.assemble(tokens: signed, tokenizer: tok, features: [feature, feature], counts: [3, 3], norm: norm)
        #expect(cards.count == 2 && cards[0].points.count == 3 && cards[0].shape == 1 && cards[1].shape == 0)
        // row 1: xyz 0.1 off the root (0.1, 0.5, 0); width -2 sd + mu < 0 clips to 0; thickness 1 sd + mu
        #expect(Self.close(cards[0].points[1], [0.2, 0.5, 0, 0, 0.015, 1, 0, 0], 1e-7))
        #expect(Self.close(cards[1].points[0], [-0.1, 0.5, 0, 0.01, 0.005, 0, 0.6, 0.8], 1e-7))
    }

    @Test func chainsDecodeLikeUpstream() {
        var row = [Double](repeating: 0, count: 27)
        for i in 0..<8 { row[3 * i + 1] = Double(i) } // a straight chain of length 7 along y
        row[24] = 4.5; row[25] = 1.7; row[26] = 1
        var empty = row; empty[26] = -0.2
        let chains = HairDeckCards.decodeChains([row, empty], mu: [Double](repeating: 0, count: 26), sd: [Double](repeating: 1, count: 26))
        #expect(chains.count == 1)
        #expect(chains[0].joints.count == 4) // numpy rounds 4.5 to even
        #expect(Self.close(chains[0].joints.map { $0[1] }, [0, 7.0 / 3, 14.0 / 3, 7], 1e-12))
        #expect(chains[0].stiffness == 1)
    }

    @Test func cropRuleAndModelInput() {
        let box = HairDeckCrop.box(hair: (10, 20, 30, 60), face: (15, 40, 25, 50))!
        // union (10, 20, 30, 60): centre (20, 40), side 40 x 1.16 = 46.4
        let got: [Double] = [box.0, box.1, box.2, box.3], want: [Double] = [-3.2, 16.8, 43.2, 63.2]
        #expect(Self.close(got, want, 1e-9))
        #expect(HairDeckCrop.box(hair: nil, face: nil) == nil)
        var m = [Bool](repeating: false, count: 6 * 4); m[1 * 6 + 2] = true; m[3 * 6 + 4] = true
        #expect(HairDeckCrop.maskBox(m, width: 6, height: 4)! == (2, 1, 5, 4))
        // white outside the image and where the matte is 0
        let rgb = [UInt8](repeating: 0, count: 4 * 4 * 3)
        var matte = [UInt8](repeating: 255, count: 16); matte[0] = 0
        let crop = HairDeckCrop.modelInput(rgb: rgb, matte: matte, width: 4, height: 4, box: (-4, 0, 4, 8), size: 8)
        #expect(crop[0] == 255 && crop[(7 * 8 + 7) * 3] == 255) // outside the image
        #expect(crop[(1 * 8 + 6) * 3] == 0) // inside the image, matte 1
        let mi = HairDeckCrop.matteInput(matte: matte, width: 4, height: 4, box: (-4, 0, 4, 8), size: 8)
        #expect(!mi[0] && mi[1 * 8 + 6] && !mi[7 * 8 + 6])
        #expect(HairDeckCrop.matteInput(matte: [UInt8](repeating: 0, count: 16), width: 4, height: 4, box: (0, 0, 4, 4), size: 4).allSatisfy { $0 })
    }

    /// The preset's rules: every hair instance above 0.5 except non-top ones lying mostly on fur; the best face inside
    /// the largest person; the 0.2 fallback only when neither hair nor face passes.
    @Test func hairAndFaceSelection() {
        func inst(_ score: Float, _ id: Int, _ on: [Int]) -> HairDeckPrep.Instance {
            var w = [Bool](repeating: false, count: 10)
            for i in on { w[i] = true }
            return HairDeckPrep.Instance(score: score, id: id, work: w, area: on.count)
        }
        let sel = HairDeckPrep.select([
            "hair": [inst(0.9, 0, [0, 1]), inst(0.7, 1, [5, 6]), inst(0.6, 2, [2]), inst(0.3, 3, [3])],
            "fur": [inst(0.8, 4, [5, 6, 7])],
            "face": [inst(0.95, 5, [8]), inst(0.8, 6, [2, 3])],
            "person": [inst(0.9, 7, [0, 1, 2, 3, 4]), inst(0.5, 8, [8, 9])]
        ])
        #expect(sel.hair.map(\.id) == [0, 2] && sel.face?.id == 6 && !sel.fallback)
        let low = HairDeckPrep.select(["hair": [inst(0.3, 0, [0]), inst(0.25, 1, [1])], "face": [inst(0.21, 2, [2])]])
        #expect(low.fallback && low.hair.map(\.id) == [0] && low.face?.id == 2)
        let none = HairDeckPrep.select(["face": [inst(0.1, 0, [0])]])
        #expect(none.hair.isEmpty && none.face == nil)
    }

    @Test func glbContainerAndScene() throws {
        let card = HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)
        let hair = try #require(HairDeckScene.hairMesh([card], hairColor: [0.5, 0.4, 0.3], cardColors: [HairDeckMeshFixture.colors]))
        #expect(hair.vertexCount == 4 * card.points.count && hair.colors?.count == 4 * hair.vertexCount && hair.baseColor == [1, 1, 1, 1])
        let (sv, sf) = HairDeckScene.icosphere(4)
        #expect(sv.count == 2562 && sf.count == 5120)
        let head = HairDeckScene.headMesh()
        let chain = HairDeckCards.Chain(path: [], joints: [[0, 0, 0], [0, -0.01, 0], [0, -0.03, 0.01]], stiffness: 0.5)
        let tubes = try #require(HairDeckScene.chainMesh([chain]))
        let data = try HairDeckScene.glb([hair, head, tubes])
        #expect(data.count % 4 == 0)
        let u32 = { (o: Int) in data[o..<(o + 4)].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) } }
        #expect(u32(0) == 0x4654_6C67 && u32(4) == 2 && Int(u32(8)) == data.count && u32(16) == 0x4E4F_534A)
        let json = try #require(try JSONSerialization.jsonObject(with: data[20..<(20 + Int(u32(12)))]) as? [String: Any])
        #expect((json["meshes"] as? [Any])?.count == 3 && (json["nodes"] as? [Any])?.count == 3)
        // colours along the card: the root takes the first bin's colour, linear, times the card's brightness
        let k = HairDeckScene.brightness(0)
        #expect((0.78...1).contains(k))
        let expected = UInt8(HairDeckCards.srgbToLinear(HairDeckMeshFixture.colors[0][0]) * k * 255 + 0.5)
        #expect(hair.colors![0] == expected)
    }

    @Test func requestLimits() throws {
        let ok = try HairDeckAdapter.request(["image": ["path": "/x.png"], "variations": 3, "seed": 9, "chains": false])
        #expect(ok == HairDeckAdapter.Request(path: "/x.png", seed: 9, variations: 3, steps: 50, cfg: 2, chains: false, colors: true))
        for bad: JSONObject in [
            [:], ["image": ["path": "/x.png"], "variations": 5], ["image": ["path": "/x.png"], "steps": 0],
            ["image": ["path": "/x.png"], "cfg": 0.5], ["image": ["path": "/x.png"], "seed": 1.5], ["image": ["path": "/x.png"], "colors": "yes"]
        ] {
            #expect(throws: WorkerFailure.self) { _ = try HairDeckAdapter.request(bad) }
        }
    }

    /// The whole request through the adapter at miniature size with random weights (no SAM: the whole picture is the
    /// head box): files, variations and the GLB come back; cancellation stops it.
    @Test(.heavy, .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] != nil))
    func randomWeightRequestThroughTheAdapter() throws {
        NativeRuntime.prepare()
        let previousLab = getenv("ARSENAL_NATIVE_LAB").map { String(cString: $0) }
        setenv("ARSENAL_NATIVE_LAB", "1", 1)
        defer { if let previousLab { setenv("ARSENAL_NATIVE_LAB", previousLab, 1) } else { unsetenv("ARSENAL_NATIVE_LAB") } }
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("hairdeck-lab-" + UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let out = root.appendingPathComponent("out")
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        let fixture =
            try JSONSerialization.jsonObject(
                with: Data(
                    contentsOf: URL(fileURLWithPath: #filePath)
                        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
                        .appendingPathComponent("models/hairdeck/gate/no-weights.json"))) as? [String: Any]
        let png = root.appendingPathComponent("character.png")
        let encoded = try #require((fixture?["files"] as? [String: String])?["character.png"])
        try #require(Data(base64Encoded: encoded)).write(to: png)
        let adapter = HairDeckAdapter()
        try adapter.load(
            NativeLoadContext(["model_dir": .string(root.path), "weights_dir": .string(root.path), "dtype": "fp16", "config": ["random_weights": true]]),
            cancellation: NativeCancellation())
        try NativeParameters.requireHalf(adapter.parameters)
        var events = 0
        let result = try adapter.run(
            "image_to_hair", input: ["image": ["path": .string(png.path)], "out_dir": .string(out.path), "steps": 2, "variations": 2],
            cancellation: NativeCancellation(), emit: { _ in events += 1 })
        let files = result["files"]?.array?.compactMap { $0.object?["id"]?.string } ?? []
        #expect(files.first == "model_input" && files.contains("hair-0") && files.contains("cards-1") && files.contains("chains-0"))
        #expect(result["variations"]?.array?.count == 2 && events > 3)
        #expect(result["notes"]?.array?.contains(.string("input_alpha")) == true)
        let cancelled = NativeCancellation()
        cancelled.cancel()
        #expect(throws: WorkerFailure.self) {
            _ = try adapter.run("image_to_hair", input: ["image": ["path": .string(png.path)], "out_dir": .string(out.path)], cancellation: cancelled, emit: { _ in })
        }
    }

    /// Review fix (8 Nov): a NaN or an infinity in the generated values used to reach Foundation's JSON writer, whose
    /// Objective-C exception killed the Geometry worker. Every writer and the engine's checks now refuse them with a
    /// normal worker failure.
    @Test func nonFiniteValuesEndTheRequestWithAWorkerFailure() throws {
        #expect(throws: HairDeckError.self) { try HairDeckError.requireFinite([0, .nan], "card tokens") }
        #expect(throws: HairDeckError.self) { try HairDeckError.requireFinite([1, -.infinity], "chains") }
        try HairDeckError.requireFinite([0, 1, -2.5], "fine")
        var card = HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)
        card.points[2][1] = .nan
        do {
            _ = try HairDeckAdapter.cardsJSON([card], colors: nil)
            Issue.record("non-finite cards were written")
        } catch let error as HairDeckError {
            let failure = HairDeckAdapter.workerFailure(error)
            #expect(failure.code == "non_finite_output")
        }
        let chain = HairDeckCards.Chain(path: [[0, 0, 0]], joints: [[0, .infinity, 0], [0, 0, 0]], stiffness: 0.5)
        #expect(throws: HairDeckError.self) { _ = try HairDeckAdapter.chainsJSON([chain]) }
        var hair = try #require(HairDeckScene.hairMesh([HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)], hairColor: [0.5, 0.4, 0.3], cardColors: nil))
        hair.positions[4] = .nan
        #expect(throws: HairDeckError.self) { _ = try HairDeckScene.glb([hair]) }
        _ = try HairDeckAdapter.cardsJSON([HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)], colors: nil)
    }

    /// Review fix (8 Nov): a mesh with vertices but no triangles made an invalid GLB primitive. Degenerate cards are
    /// skipped, a hair mesh of only degenerate cards is nil, and the writer refuses a mesh without triangles.
    @Test func meshesWithoutTrianglesAreSkippedOrRefused() throws {
        let point: [Double] = [0, 0.4, 0, 0, 0, 1, 0, 0]
        let collapsed = HairDeckCard(points: Array(repeating: point, count: 5), shape: 0)
        #expect(HairDeckScene.hairMesh([collapsed], hairColor: [0.5, 0.4, 0.3], cardColors: nil) == nil)
        let good = HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)
        let mixed = try #require(HairDeckScene.hairMesh([collapsed, good], hairColor: [0.5, 0.4, 0.3], cardColors: nil))
        #expect(mixed.vertexCount == 4 * good.points.count && mixed.uvs?.count == 2 * mixed.vertexCount && mixed.colors?.count == 4 * mixed.vertexCount)
        #expect(HairDeckScene.chainMesh([HairDeckCards.Chain(path: [], joints: [], stiffness: 0)]) == nil)
        var bare = HairDeckMesh(name: "bare", baseColor: [1, 1, 1, 1], roughness: 0.5)
        bare.positions = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        do {
            _ = try HairDeckScene.glb([bare])
            Issue.record("a mesh without triangles was written")
        } catch let error as HairDeckError {
            #expect(error.code == "invalid_mesh")
        }
        bare.faces = [0, 1, 3] // index out of range
        #expect(throws: HairDeckError.self) { _ = try HairDeckScene.glb([bare]) }
        bare.faces = [0, 1, 2]
        _ = try HairDeckScene.glb([bare])
    }

    /// Review fix (11 Nov): the empty-result guard counted cards with three or more points, but a card can have them and
    /// still draw no face, so a request whose every hair mesh was nil succeeded without a hair GLB. It now fails with
    /// `no_hair_cards` unless a hair GLB was written. CPU only: hand-made cards, no inference.
    @Test func allDegenerateCardsFailWithNoHairCards() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("hairdeck-empty-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let point: [Double] = [0, 0.4, 0, 0, 0, 1, 0, 0]
        let collapsed = HairDeckCard(points: Array(repeating: point, count: 5), shape: 0)
        func variation(_ seed: UInt64, _ cards: [HairDeckCard]) -> HairDeckEngine.Variation {
            HairDeckEngine.Variation(seed: seed, cards: cards, cardColors: nil, chains: nil, tokens: [])
        }
        var notes: [String] = []
        do {
            _ = try HairDeckAdapter.writeVariations([variation(0, [collapsed]), variation(1, [collapsed, collapsed])], root: root, hairColor: [0.5, 0.4, 0.3], notes: &notes)
            Issue.record("a result without any hair GLB was accepted")
        } catch let failure as WorkerFailure {
            #expect(failure.code == "no_hair_cards")
        }
        #expect(notes == ["no_cards_seed0", "no_cards_seed1"])
        // One drawable variation is enough; the empty one is noted.
        notes = []
        let good = HairDeckCard(points: HairDeckMeshFixture.cards[0].points, shape: 0)
        let written = try HairDeckAdapter.writeVariations([variation(2, [collapsed]), variation(3, [good])], root: root, hairColor: [0.5, 0.4, 0.3], notes: &notes)
        #expect(written.files.compactMap { $0.object?["id"]?.string } == ["cards-2", "cards-3", "hair-3"])
        #expect(written.records.count == 2 && notes == ["no_cards_seed2"])
    }

    /// A safetensors file of float32 tensors, written by hand (no MLX).
    static func safetensors(_ tensors: [(String, [Int], [Float])]) -> Data {
        var header: [String: Any] = [:], body = Data(), offset = 0
        for (name, shape, values) in tensors {
            header[name] = ["dtype": "F32", "shape": shape, "data_offsets": [offset, offset + 4 * values.count]]
            values.withUnsafeBufferPointer { body.append(Data(buffer: $0)) }
            offset += 4 * values.count
        }
        var json = (try? JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])) ?? Data()
        while json.count % 8 != 0 { json.append(0x20) }
        var size = UInt64(json.count).littleEndian
        return Data(bytes: &size, count: 8) + json + body
    }

    /// Review fix (8 Nov): Get's conversion closure on a tiny fake release with both component assets: the release's
    /// tensors and DINOv3's in FP16, the JSON files copied, SAM 3.1's config in the port's form (a config-only source
    /// yields no tensors), everything under the declared component folders, each file once in the receipt; a missing
    /// asset is refused.
    @Test func getConvertsTheReleaseAndBothComponents() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("hairdeck-get-" + UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let source = root.appendingPathComponent("source"), dino = root.appendingPathComponent("dino"), sam = root.appendingPathComponent("sam")
        for dir in [source.appendingPathComponent("ckpt/image_model"), source.appendingPathComponent("data"), dino, sam] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try Self.safetensors([("inp.weight", [2, 2], [1, 2, 3, 4]), ("ctx_pos", [1, 2], [0.5, 0.25])])
            .write(to: source.appendingPathComponent(HairDeckWeights.imageModel))
        try Data(#"{"root_mu": [0, 0.47, 0], "root_sd": [1, 1, 1]}"#.utf8).write(to: source.appendingPathComponent(HairDeckWeights.tokenStats))
        try Self.safetensors([("layer.0.norm1.weight", [2], [3, 4])]).write(to: dino.appendingPathComponent("model.safetensors"))
        try Data("{}".utf8).write(to: dino.appendingPathComponent("config.json"))
        let metaConfig =
            #"{"model_type":"sam3_video","detector_config":{"vision_config":{"scale_factors":[4.0,2.0,1.0,0.5]}},"tracker_config":{"vision_config":{"scale_factors":[4.0,2.0,1.0,0.5]}}}"#
        try Data(metaConfig.utf8).write(to: sam.appendingPathComponent("config.json"))
        func request(_ out: String, _ assets: JSONObject) -> JSONObject {
            [
                "src_dir": .string(source.path), "dst_dir": .string(root.appendingPathComponent(out).path), "dtype": "fp16", "group_size": 64,
                "recipe": .string(HairDeckAdapter.recipe), "assets": .object(assets)
            ]
        }
        let both: JSONObject = ["hairdeck-dinov3": .string(dino.path), "hairdeck-sam31": .string(sam.path)]
        let receipt = try HairDeckAdapter.conversion.run(request("out", both), cancellation: NativeCancellation())
        let paths = receipt["files"]?.array?.compactMap { $0.object?["path"]?.string } ?? []
        #expect(
            paths.sorted() == [
                "ckpt/image_model/model.safetensors", "components/hairdeck-dinov3/config.json", "components/hairdeck-dinov3/model.safetensors",
                "components/hairdeck-sam31/config.json", "data/token_stats_head.json"
            ])
        let out = root.appendingPathComponent("out")
        let image = try TensorArchive(out.appendingPathComponent(HairDeckWeights.imageModel))
        #expect(image.entries.count == 2 && image.entries.values.allSatisfy { $0.dtype == .float16 })
        let encoder = try TensorArchive(out.appendingPathComponent(HairDeckWeights.dinoComponent + "/model.safetensors"))
        #expect(encoder.entries["layer.0.norm1.weight"]?.dtype == .float16)
        let samConfig = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent(HairDeckWeights.samComponent + "/config.json"))) as? [String: Any]
        #expect(samConfig?["model_type"] as? String == "sam3.1_video")
        #expect(
            ((samConfig?["detector_config"] as? [String: Any])?["vision_config"] as? [String: Any])?["scale_factors"] as? [Double] == [4, 2, 1])
        #expect(throws: (any Error).self) {
            _ = try HairDeckAdapter.conversion.run(request("missing", ["hairdeck-dinov3": .string(dino.path)]), cancellation: NativeCancellation())
        }
    }
}
