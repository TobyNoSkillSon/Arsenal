// SPDX-License-Identifier: MIT
import CryptoKit
import Foundation
import ArsenalWire
import IntegrationKit
import MLX
import MLXTrellis
import Testing
@testable import GeometryWorker
@testable import MLXCoLa3D

/// CoLa3D without inference: checkpoint layouts, Utonia's serialization codes, the segmentation post-process, the o-voxel
/// voxel set, the crop box and the scene GLB, each against values computed once from the maker's code
/// (`lab/scripts/fixtures.py`, `lab/scripts/ovoxel_ref.py`: o-voxel's own intersect_qef compiled with Eigen).
struct CoLa3DTests {
    /// SHA-256 of the sorted `name=shape` list of each converted component, from the maker's checkpoint headers
    /// (HF mastercai/CoLa3D 470083aa…, Pointcept/Utonia 9457f025…) after Get's drops.
    static let layouts: [String: (String, Int)] = [
        "head": ("2774fc62b20efbc422f913ec0410d2de9a8d556f62e1697ab365036bed101739", 349),
        "struct_flow": ("9674a0f9c77df040c604aa65512451208e7bb55c64a83c70fc6092c400c43e27", 640),
        "shape_flow": ("9ec52203a590badfa12efdc9cbd6f397cf27dab43733a67ae982926e2c5afa5e", 640),
        "geometry_dec": ("0eebda8196354fce8c032a081b0e31517f40cb71c47b53f1d55f18b2e2d2c9f1", 292),
        "utonia": ("4bce588b62d6078769af2639516ee92847491f977ca0db9a6b610687e296edf5", 452)
    ]

    @Test func componentLayoutsMatchTheMakersCheckpoints() {
        let components = CoLa3DSpec(lab: false).components
        for (name, (digest, count)) in Self.layouts {
            let shapes = components[name]!
            #expect(shapes.count == count, "\(name): \(shapes.count) tensors, checkpoint has \(count)")
            let text = shapes.keys.sorted().map { $0 + "=" + shapes[$0]!.map(String.init).joined(separator: ",") }.joined(separator: "\n")
            let actual = SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
            #expect(actual == digest, "\(name) layout differs from the maker's checkpoint")
        }
        #expect(CoLa3DAdapter.dropped("struct_flow", "rope_phases") && CoLa3DAdapter.dropped("utonia", "enc.enc3.block7.attn.rope.inv_freq"))
        #expect(CoLa3DAdapter.dropped("utonia", "embedding.mask_token") && !CoLa3DAdapter.dropped("head", "rope_phases"))
        #expect(Set(CoLa3DAdapter.checkpoints.values).union(["utonia", "struct_dec", "dino"]) == Set(CoLa3DSpec.files.keys))
    }

    @Test func serializationCodesMatchUtonia() {
        let points = [(0, 0, 0), (1, 2, 3), (1023, 5, 700), (512, 511, 3), (77, 900, 1000), (300, 301, 302)]
        #expect(UtoniaSerialization.depth(maxCoordinate: 1023) == 11 && UtoniaSerialization.depth(maxCoordinate: 1024) == 11)
        #expect(UtoniaSerialization.depth(maxCoordinate: 63) == 7 && UtoniaSerialization.depth(maxCoordinate: 62) == 6)
        let expected: [UtoniaOrder: [Int64]] = [
            .z: [0, 29, 749919206, 575218843, 460622724, 117673930],
            .zTrans: [0, 43, 443135958, 345131309, 766281602, 117673932],
            .hilbert: [0, 22, 592782556, 421827136, 918662437, 84052831],
            .hilbertTrans: [0, 50, 902112586, 268435446, 576376101, 84052825]
        ]
        for (order, codes) in expected {
            #expect(points.map { UtoniaSerialization.code(order, $0.0, $0.1, $0.2, depth: 11) } == codes, "\(order.rawValue)")
        }
    }

    @Test func standardPostProcessMatchesTheMaker() {
        var coords: [Int32] = []
        for x in 0..<4 { for y in 0..<4 { for z in 0..<3 { coords += [Int32(x), Int32(y), Int32(z)] } } }
        let result = SceneSegmentation.standard(logits: Self.segLogits, queries: 5, coords: coords, minObjectVoxels: 3)
        #expect(result.parts == 3)
        #expect(result.primary == Self.segPrimary)
        #expect(result.multihot.map { $0.map { $0 ? 1 : 0 } } == Self.segMultihot)
    }

    @Test func voxelSetMatchesOVoxel() {
        let faces = (0..<Int32(Self.triangles.count / 3)).map { $0 }
        let voxels = SurfaceVoxels.voxelize(vertices: Self.triangles, faces: faces, resolution: 1024)
        var rows: [(Int32, Int32, Int32)] = []
        for i in 0..<(voxels.count / 3) { rows.append((voxels[3 * i], voxels[3 * i + 1], voxels[3 * i + 2])) }
        rows.sort { ($0.0, $0.1, $0.2) < ($1.0, $1.1, $1.2) }
        #expect(rows.count == 35383)
        let text = rows.map { "\($0.0),\($0.1),\($0.2)" }.joined(separator: "\n")
        #expect(SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined() == "ef440c5dac84cf8cf1859754d2a9d30f0027e12ea39be4bbff8afba20946b44b")
    }

    /// Regression (installed app, 8 Nov): Load read pipeline.json from the model folder, which the catalog does not ship.
    /// Load reads only the weights: a folder holding pipeline.json must not satisfy it, and the error names the weights file.
    /// No bank is touched (pipeline.json is read first), so this needs no GPU.
    @Test func loadReadsNothingFromTheModelFolder() throws {
        #expect(CoLa3DAdapter.folderFiles.isEmpty)
        #expect(CoLa3DAdapter.weightFiles.first == "components/cola3d-trellis2-pipeline/pipeline.json")
        #expect(CoLa3DAdapter.components.values.contains("components/cola3d-trellis2-pipeline"))
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("cola3d-folder-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appendingPathComponent("folder"), weights = root.appendingPathComponent("weights")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: weights, withIntermediateDirectories: true)
        try Data(#"{"args": {}}"#.utf8).write(to: folder.appendingPathComponent("pipeline.json"))
        let context = try NativeLoadContext(["weights_dir": .string(weights.path), "model_dir": .string(folder.path), "dtype": "fp16"])
        do {
            try CoLa3DAdapter().load(context, cancellation: NativeCancellation())
            Issue.record("Load succeeded without the weights' pipeline.json")
        } catch let failure as WorkerFailure {
            #expect(failure.code == "missing_asset" && failure.message.contains(CoLa3DAdapter.pipelineFile), "\(failure.message)")
        }
    }

    @Test func cropBoxTruncatesLikeInt() {
        #expect(CoLa3DImage.cropBox(minX: 0, minY: 0, maxX: 5, maxY: 0) == (0, -2, 5, 2))
        #expect(CoLa3DImage.cropBox(minX: 10, minY: 20, maxX: 30, maxY: 25) == (10, 12, 30, 32))
    }

    @Test func sceneGLBHasOneNodePerObject() throws {
        let a: (vertices: [Float], faces: [Int32]) = ([0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 2])
        let b: (vertices: [Float], faces: [Int32]) = ([0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1], [0, 1, 2, 1, 3, 2])
        let data = try SceneExport.glb([a, b])
        #expect(data.prefix(4) == Data("glTF".utf8))
        let jsonLength = Int(data[12]) | Int(data[13]) << 8 | Int(data[14]) << 16 | Int(data[15]) << 24
        let json = try #require(try JSONSerialization.jsonObject(with: data.subdata(in: 20..<(20 + jsonLength))) as? [String: Any])
        #expect((json["nodes"] as? [Any])?.count == 2 && (json["meshes"] as? [Any])?.count == 2 && (json["materials"] as? [Any])?.count == 2)
        let accessors = try #require(json["accessors"] as? [[String: Any]])
        #expect(accessors.map { $0["count"] as? Int } == [3, 3, 3, 4, 4, 6])
        #expect(SceneExport.yUp([1, 2, 3]) == [1, 3, -2])
        #expect(throws: (any Error).self) { try SceneExport.glb([([0, 0, 0], [0, 1, 2])]) }
        let png = try SceneExport.preview([a, b], size: 64)
        #expect(png.prefix(4) == Data([0x89, 0x50, 0x4E, 0x47]))
    }
    static let segLogits: [Float] = [
        4.068385601043701, 2.7194950580596924, 2.449442148208618, -1.0206141471862793, -0.595939040184021, 2.9452314376831055, 1.1394526958465576, -0.11212887614965439,
        1.4937711954116821, -3.6946496963500977, 7.1330976486206055, -0.1928643137216568, 1.3607568740844727, -0.27313268184661865, -0.7581971287727356, 4.926220417022705,
        1.6490271091461182, -0.4050597548484802, -0.30557236075401306, 1.3713972568511963, 2.2593188285827637, -3.0287671089172363, 0.7899637222290039, -1.3411316871643066,
        -3.8406810760498047, 2.3718926906585693, -0.9351950883865356, -2.3864049911499023, 3.0150723457336426, 0.07327565550804138, 5.794498443603516, -0.46626415848731995,
        -1.4871920347213745, 0.7699876427650452, 1.434471607208252, 3.3999788761138916, 1.089335560798645, 2.0857510566711426, -0.4139128625392914, -1.6270310878753662,
        4.695301055908203, 0.4950914680957794, 2.1976256370544434, -2.5691616535186768, -1.3232258558273315, 2.3236660957336426, -3.468029737472534, 0.2528690993785858,
        1.0556083917617798, -1.4775800704956055, 6.771294116973877, 1.6438486576080322, 1.2547529935836792, 0.8034141659736633, 1.9113391637802124, 1.3360402584075928,
        1.2278592586517334, 1.205553650856018, -3.5354371070861816, 0.694060206413269, 3.499157428741455, 1.5630453824996948, -0.8781243562698364, -0.036481715738773346,
        0.6857030391693115, 2.247476577758789, 1.1971932649612427, -0.20992638170719147, 0.9849652647972107, -1.0436750650405884, 6.172403335571289, 1.2104039192199707,
        -0.356050044298172, 1.2639143466949463, 2.519510269165039, 7.582350730895996, -3.1471526622772217, 1.7662636041641235, 0.930137038230896, -0.18772156536579132,
        1.9866700172424316, 2.5143771171569824, -2.5234758853912354, 1.133890986442566, 2.60373592376709, 0.8006613254547119, -0.605035662651062, -2.618433713912964,
        0.48810821771621704, 3.02875018119812, 8.047111511230469, -3.5562288761138916, -1.1498980522155762, 1.407090187072754, 3.158745288848877, 4.842421531677246,
        -1.4923039674758911, 0.5942630171775818, -0.033238403499126434, -0.40748143196105957, -1.4689421653747559, 4.774519443511963, 0.6157592535018921, -0.18596825003623962,
        -0.4433758854866028, -2.5698330402374268, 3.027648687362671, 2.4128992557525635, -0.38111650943756104, -2.87939453125, 2.6688857078552246, 5.060530662536621,
        4.216174125671387, 0.12502433359622955, -0.9227691292762756, -2.895289421081543, 6.647676467895508, 5.1390228271484375, -1.6418699026107788, -1.2941752672195435,
        1.1923775672912598, 2.3393092155456543, -0.5411167144775391, -0.6996753811836243, 0.38391777873039246, 2.1896369457244873, 4.044135093688965, 1.8378201723098755,
        -0.8397777676582336, 0.6555970907211304, -4.276451110839844, 1.1001038551330566, 1.5918267965316772, -1.1802988052368164, 1.15982985496521, 1.0846885442733765,
        6.644557952880859, 1.6237181425094604, 2.033982753753662, -0.2233426570892334, -1.3965703248977661, 2.5368824005126953, -0.9760878682136536, -2.2596583366394043,
        -1.094887137413025, -0.18513810634613037, 4.503223896026611, -0.6777815818786621, -3.847365617752075, -0.1445659101009369, 0.4506915807723999, 6.168951034545898,
        1.155727744102478, -1.2871214151382446, -1.4475531578063965, 4.021194934844971, 5.513276100158691, 3.662879705429077, 4.258889198303223, -1.636167287826538,
        0.7705386281013489, 4.91633415222168, 1.1192244291305542, 1.0838044881820679, 0.40410926938056946, 0.34825849533081055, 0.9950001239776611, -0.33080238103866577,
        -1.4952393770217896, 0.25217461585998535, -0.9350925087928772, 5.237041473388672, 1.6381514072418213, 0.6173847317695618, 0.6323362588882446, 0.18589337170124054,
        3.1044042110443115, -0.3290025293827057, -0.9912921190261841, 0.7759742736816406, 0.02822682447731495, 5.1625823974609375, -2.657296657562256, 1.7755578756332397,
        -1.5253925323486328, -1.4685643911361694, 3.605113983154297, -1.1267691850662231, 0.5822504162788391, -1.148329496383667, -2.1389551162719727, 2.308394432067871,
        2.623966693878174, 0.08851666003465652, -2.3350605964660645, 0.01675480604171753, 0.8881070613861084, 3.5791330337524414, -3.0489563941955566, 0.9575054049491882,
        1.0872513055801392, 1.0999844074249268, 0.600553035736084, 1.9943441152572632, 7.935150623321533, 0.5220325589179993, 5.898193359375, 0.3218090832233429,
        0.6728505492210388, -0.2534230947494507, 1.2636114358901978, 2.117231845855713, 1.5835264921188354, -1.0106030702590942, -2.181306838989258, 0.7304978966712952,
        7.385910987854004, 1.9233564138412476, -1.0312997102737427, 1.3961193561553955, -0.9084182381629944, 3.7519609928131104, 0.17905698716640472, -4.63443660736084,
        0.383229523897171, -2.059218406677246, 2.6052026748657227, -2.9487807750701904, -3.033116340637207, -1.8865288496017456, 1.6511945724487305, 7.332082748413086,
        -0.050410207360982895, 2.183581829071045, -0.5279613137245178, -3.8239457607269287, 4.299833297729492, 0.8912965059280396, -0.8572331070899963, 0.6044484972953796
    ]
    static let segPrimary = [0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    static let segMultihot: [[Int]] = [
        [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1]
    ]
    static let triangles: [Float] = [
        0.28711599111557007, 0.31122809648513794, 0.017084196209907532, 0.2579232156276703, 0.2536033093929291, 0.036255378276109695, 0.3235461115837097, 0.28532978892326355,
        -0.02320685423910618, -0.11051125079393387, 0.42425668239593506, 0.3230130672454834, -0.07742584496736526, 0.41212740540504456, 0.33651044964790344, -0.04194584861397743,
        0.4248749911785126, 0.3402269184589386, 0.15356147289276123, 0.3036572337150574, -0.25060799717903137, 0.12258081883192062, 0.33370035886764526, -0.24654990434646606,
        0.15213324129581451, 0.3016418516635895, -0.2572990357875824, 0.24231329560279846, -0.13008423149585724, -0.29436764121055603, 0.21565929055213928, -0.15702925622463226,
        -0.34891676902770996, 0.27658551931381226, -0.16388416290283203, -0.37551817297935486, -0.472360759973526, 0.4120427668094635, -0.40572598576545715, -0.4468560814857483,
        0.36468732357025146, -0.3292948603630066, -0.41987094283103943, 0.46285349130630493, -0.35349929332733154, 0.16368383169174194, 0.007953589782118797, -0.262196809053421,
        0.17144867777824402, -0.033194780349731445, -0.23202380537986755, 0.15483742952346802, -0.037128932774066925, -0.24302884936332703, -0.14652660489082336,
        0.15589861571788788, 0.06279127299785614, -0.07856299728155136, 0.1811138242483139, 0.07213493436574936, -0.14165280759334564, 0.20456601679325104, 0.06962080299854279,
        -0.028134167194366455, 0.4124678671360016, -0.17780999839305878, -0.020083842799067497, 0.452833890914917, -0.17995676398277283, -0.05624023824930191, 0.35756832361221313,
        -0.17059293389320374, 0.276567667722702, -0.3301059305667877, -0.10100400447845459, 0.29573363065719604, -0.3198770582675934, -0.0823979601264, 0.3479624390602112,
        -0.29409292340278625, -0.13269390165805817, 0.3551494777202606, -0.19864363968372345, -0.06604556739330292, 0.30893275141716003, -0.2289762645959854, -0.04614544287323952,
        0.3600025177001953, -0.20892487466335297, -0.03496428579092026, 0.3136863112449646, -0.17820993065834045, 0.23351365327835083, 0.3224208652973175, -0.1334163397550583,
        0.2483413815498352, 0.3245111405849457, -0.12476598471403122, 0.2731859087944031, -0.20292936265468597, -0.24841170012950897, -0.4020468294620514, -0.2364300638437271,
        -0.29468056559562683, -0.4160621166229248, -0.2339317500591278, -0.2481832504272461, -0.3594801127910614, -0.07908318191766739, 0.1543346643447876, -0.10125467926263809,
        -0.11089787632226944, 0.13167892396450043, -0.1551400125026703, -0.12713707983493805, 0.23382222652435303, -0.16629144549369812, -0.4387288987636566, 0.03353960067033768,
        0.011761168017983437, -0.3925873637199402, -0.0008579796995036304, -0.05503744259476662, -0.40773749351501465, 0.0057695889845490456, -0.03944794088602066, -0.5, -0.5,
        0.10000000149011612, -0.41999998688697815, -0.5, 0.10000000149011612, -0.5, -0.4300000071525574, 0.11999999731779099, 0.10000000149011612, 0.10000000149011612,
        0.10000000149011612, 0.10000000149011612, 0.10000000149011612, 0.10040000081062317, 0.10029999911785126, 0.10000000149011612, 0.10000000149011612
    ]
}

/// Opt-in checks on the trained weights. COLA3D_WEIGHTS is a converted snapshot (written by `convertsTheMakersCheckpoints`
/// from COLA3D_SOURCE, the four pinned .pt files, and COLA3D_UTONIA / COLA3D_DINOV3 / COLA3D_SSDEC / COLA3D_PIPELINE, the asset folders);
/// COLA3D_PARITY_DIR holds the maker's captures (`lab/scripts/ref_*.py`: bf16 on MPS, Utonia also FP32 on the CPU).
/// Tolerances are BF16's for one pass: cosine above 0.999 and relative RMS under 2^-5 (stacks: 2^-4).
@Suite(.serialized)
struct CoLa3DParityTests {
    static let env = ProcessInfo.processInfo.environment
    static var weights: URL? { env["COLA3D_WEIGHTS"].map { URL(fileURLWithPath: $0) } }
    static var parity: Bool { env["COLA3D_PARITY_DIR"] != nil && weights != nil }

    static func capture(_ name: String) throws -> [String: MLXArray] {
        try MLX.loadArrays(url: URL(fileURLWithPath: env["COLA3D_PARITY_DIR"]!).appendingPathComponent(name))
    }
    static func bank(_ component: String, lab: Bool = false) throws -> TrellisWeights {
        let bank = TrellisWeights(shapes: CoLa3DSpec(lab: lab).components[component]!)
        try bank.load(archives: [weights!.appendingPathComponent(CoLa3DSpec.files[component]!)], precision: "fp16", cancellation: NativeCancellation())
        return bank
    }
    @discardableResult
    static func expectClose(_ name: String, _ candidate: MLXArray, _ reference: MLXArray, relative: Float = 1.0 / 32, cosine minimum: Float = 0.999) -> Float {
        #expect(candidate.shape == reference.shape, "\(name) shape \(candidate.shape) != \(reference.shape)")
        let a = candidate.asType(.float32).reshaped([-1]), b = reference.asType(.float32).reshaped([-1])
        let cosine = ((a * b).sum() / (MLX.sqrt((a * a).sum()) * MLX.sqrt((b * b).sum()) + 1e-20)).item(Float.self)
        let rel = (MLX.sqrt(((a - b) * (a - b)).sum()) / (MLX.sqrt((b * b).sum()) + 1e-20)).item(Float.self)
        print("PARITY \(name): cosine \(cosine) relL2 \(rel) maxAbs \(MLX.abs(a - b).max().item(Float.self))")
        #expect(cosine > minimum, "\(name) cosine \(cosine)")
        #expect(rel < relative, "\(name) relL2 \(rel)")
        return rel
    }

    /// Every path the conversion request reads (the release, the output and the four assets) must be set.
    static var conversionInputs: Bool {
        ["COLA3D_SOURCE", "COLA3D_WEIGHTS", "COLA3D_UTONIA", "COLA3D_DINOV3", "COLA3D_SSDEC", "COLA3D_PIPELINE"].allSatisfy { env[$0] != nil }
    }

    @Test(.heavy, .enabled(if: conversionInputs))
    func convertsTheMakersCheckpoints() throws {
        NativeRuntime.prepare()
        let out = Self.weights!
        guard !FileManager.default.fileExists(atPath: out.appendingPathComponent("ckpts").path) else { return }
        let request: JSONObject = [
            "recipe": "cast:geometry-cola3d-v1", "src_dir": .string(Self.env["COLA3D_SOURCE"]!), "dst_dir": .string(out.path), "dtype": "fp16",
            "group_size": 64,
            "assets": [
                "cola3d-utonia": .string(Self.env["COLA3D_UTONIA"]!), "cola3d-dinov3": .string(Self.env["COLA3D_DINOV3"]!),
                "cola3d-structure-decoder": .string(Self.env["COLA3D_SSDEC"]!),
                "cola3d-trellis2-pipeline": .string(Self.env["COLA3D_PIPELINE"]!)
            ]
        ]
        let receipt = try CoLa3DAdapter.conversion.run(request, cancellation: NativeCancellation())
        let paths = Set(receipt["files"]?.array?.compactMap { $0.object?["path"]?.string } ?? [])
        #expect(Set(CoLa3DSpec.files.values).isSubset(of: paths))
    }

    @Test(.heavy, .enabled(if: parity))
    func headMatchesTheMaker() throws {
        NativeRuntime.prepare()
        let inputs = try Self.capture("head-inputs.safetensors"), ref = try Self.capture("head-ref.safetensors")
        let head = CoLa3DHead(weights: try Self.bank("head"), config: .freeQ8)
        let latent = inputs["latent"]!.asType(.float16), utonia = inputs["utonia"]!.asType(.float16), image = inputs["img"]![0].asType(.float16)
        let xyz = inputs["coords"]![0..., 1..<4]
        let p0 = head.inputFeatures(latent: latent, utonia: utonia)
        Self.expectClose("head input features", p0, ref["p0"]!)
        let q0 = head.partQueries()
        Self.expectClose("part queries", q0, ref["q0"]!)
        let tokens = head.imageTokens(image)!
        Self.expectClose("image tokens", tokens, ref["img_tok"]!)
        let pPhases = head.phases(xyz)
        let qIndex = MLXArray((0..<8).flatMap { [Int32($0), Int32($0), Int32($0)] }).reshaped([8, 3])
        let (p1, q1) = head.block(
            0, p: ref["p0"]!.asType(.float16), q: ref["q0"]!.asType(.float16), image: ref["img_tok"]!.asType(.float16),
            pPhases: pPhases, qPhases: head.phases(qIndex))
        Self.expectClose("block 0 points", p1, ref["p1"]!)
        Self.expectClose("block 0 queries", q1, ref["q1"]!)
        let full = try head(latent: latent, utonia: utonia, coords: xyz, image: image)
        Self.expectClose("final points", full.points, ref["p"]!, relative: 1.0 / 16)
        Self.expectClose("final queries", full.queries, ref["q"]!, relative: 1.0 / 16)
        Self.expectClose("mask logits", full.logits, ref["logits"]!, relative: 1.0 / 16)
        // Assignment agreement: the decision the post-process reads.
        let agree = ((full.logits .> 0) .== (ref["logits"]! .> 0)).asType(.float32).mean().item(Float.self)
        print("PARITY mask logits sign agreement \(agree)")
        #expect(agree > 0.99)
        // The maker's head in FP32 on the CPU: how far the port and the maker's own bf16 run each sit from it.
        if let exact = try? Self.capture("head-ref-fp32.safetensors") {
            for (name, candidate) in [("p", full.points), ("q", full.queries), ("logits", full.logits)] {
                Self.expectClose("port \(name) vs FP32 maker", candidate, exact[name]!, relative: 1.0 / 16)
                Self.expectClose("maker bf16 \(name) vs FP32 maker", ref[name]!, exact[name]!, relative: 1.0 / 16)
            }
        }
    }

    /// One forward of each fine-tuned flow through TRELLIS.2's Arsenal modules, against the maker's bf16 MPS forward.
    @Test(.heavy, .enabled(if: parity && env["COLA3D_FLOWS"] != nil))
    func flowsMatchTheMaker() throws {
        NativeRuntime.prepare()
        let inputs = try Self.capture("flows-inputs.safetensors")
        func reference(_ which: String) -> [String: MLXArray]? { try? Self.capture("flows-ref-\(which).safetensors") }
        let cond = inputs["cond"]!.asType(.float16), t = inputs["t"]!.asType(.float32)
        if let ref = reference("ss") {
            let ss = SparseStructureFlowModel(weights: try Self.bank("struct_flow"), numBlocks: 30, resolution: 16, numHeads: 12)
            let v = try ss(inputs["x_ss"]!.asType(.float16), t: t, cond: cond, phases: SSGrid.ropePhases(resolution: 16, headDim: 128))
            Self.expectClose("sparse-structure flow velocity", v, ref["ss_v"]!, relative: 1.0 / 8, cosine: 0.99)
            if let exact = reference("ss-fp32") {
                Self.expectClose("structure flow: port vs FP32 maker", v, exact["ss_v"]!, relative: 1.0 / 32, cosine: 0.9995)
                Self.expectClose("structure flow: maker bf16 vs FP32 maker", ref["ss_v"]!, exact["ss_v"]!, relative: 1.0 / 8, cosine: 0.99)
            }
        }
        Memory.clearCache()
        guard let ref = reference("slat") else { return }
        let shape = SLatFlowModel(weights: try Self.bank("shape_flow"), numBlocks: 30, numHeads: 12)
        let h = try shape(SparseTensor(feats: inputs["x_slat"]!.asType(.float16), coords: inputs["coords"]!.asType(.int32)), t: t, cond: cond)
        Self.expectClose("shape flow velocity", h.feats, ref["slat_v"]!, relative: 1.0 / 8, cosine: 0.99)
        if let exact = reference("slat-fp32") {
            Self.expectClose("shape flow: port vs FP32 maker", h.feats, exact["slat_v"]!, relative: 1.0 / 32, cosine: 0.9995)
            Self.expectClose("shape flow: maker bf16 vs FP32 maker", ref["slat_v"]!, exact["slat_v"]!, relative: 1.0 / 8, cosine: 0.99)
        }
    }

    @Test(.heavy, .enabled(if: parity))
    func utoniaMatchesTheMaker() throws {
        NativeRuntime.prepare()
        let voxels = try Self.capture("utonia-inputs.safetensors")["voxels"]!.asType(.int32).asArray(Int32.self)
        let utonia = Utonia(weights: try Self.bank("utonia"), config: .base)
        let (feats, grid) = try utonia(voxels: voxels)
        for precision in ["bf16", "fp32"] {
            let ref = try Self.capture("utonia-ref-\(precision).safetensors")
            #expect(grid == ref["grid"]!.asType(.int32).reshaped([-1]).asArray(Int32.self), "stage-4 grid order (\(precision))")
            Self.expectClose("Utonia stage-4 features vs \(precision)", feats, ref["feats"]!, relative: 1.0 / 16, cosine: 0.998)
        }
    }

    @Test(.heavy, .enabled(if: parity && env["COLA3D_SMOKE_IMAGE"] != nil && env["COLA3D_SMOKE_OUT"] != nil))
    func sceneSmoke() throws {
        NativeRuntime.prepare()
        let adapter = CoLa3DAdapter()
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../../models/cola3d").standardizedFileURL
        let context = try NativeLoadContext(["weights_dir": .string(Self.weights!.path), "model_dir": .string(folder.path), "dtype": "fp16"])
        let started = Date()
        try adapter.load(context, cancellation: NativeCancellation())
        print("SMOKE load \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        let out = URL(fileURLWithPath: Self.env["COLA3D_SMOKE_OUT"]!)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let run = Date()
        let result = try adapter.run(
            "image_to_3d",
            input: [
                "image": ["path": .string(Self.env["COLA3D_SMOKE_IMAGE"]!)], "out_dir": .string(out.path), "seed": 123,
                "target_faces": .number(Double(Self.env["COLA3D_SMOKE_FACES"].flatMap(Int.init) ?? 2_000_000))
            ],
            cancellation: NativeCancellation(),
            emit: { frame in print("SMOKE \(String(format: "%.1f", Date().timeIntervalSince(run))) s \(frame)") })
        print("SMOKE run \(String(format: "%.1f", Date().timeIntervalSince(run))) s, peak \(Memory.peakMemory / 1_048_576) MiB, result \(result)")
        #expect((result["objects"]?.number ?? 0) >= 1)
        print("SMOKE scene.glb \((try? Data(contentsOf: out.appendingPathComponent("scene.glb")).count) ?? 0) bytes")
    }
}

/// The whole request through the adapter with toy-width random weights (CoLa3DSpec(lab: true)): a cutout in, a scene GLB
/// and a preview out; an opaque picture is refused with the remove-background hint.
@Suite(.serialized)
struct CoLa3DLabTests {
    static let fixture = "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAG0lEQVR4nGNgGF5gQYDGf2LwqAGjBtDWgKEJAGzu0P1EEB1aAAAAAElFTkSuQmCC"

    @Test(.heavy, .enabled(if: ProcessInfo.processInfo.environment["ARSENAL_MLX_METALLIB"] != nil))
    func miniaturePipelineWritesASceneAndPreview() throws {
        NativeRuntime.prepare()
        let previousLab = getenv("ARSENAL_NATIVE_LAB").map { String(cString: $0) }
        setenv("ARSENAL_NATIVE_LAB", "1", 1)
        defer { if let previousLab { setenv("ARSENAL_NATIVE_LAB", previousLab, 1) } else { unsetenv("ARSENAL_NATIVE_LAB") } }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("cola3d-scenario-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appendingPathComponent("out"), withIntermediateDirectories: true)
        let cutout = root.appendingPathComponent("cutout.png")
        try Data(base64Encoded: Self.fixture)!.write(to: cutout)
        let adapter = CoLa3DAdapter()
        try adapter.load(
            NativeLoadContext(["model_dir": .string(root.path), "weights_dir": .string(root.path), "dtype": "fp16", "config": ["random_weights": true]]),
            cancellation: NativeCancellation())
        try NativeParameters.requireHalf(adapter.parameters)
        #expect(Set(adapter.parameters.keys.map { String($0.split(separator: ".")[0]) }) == Set(CoLa3DSpec.files.keys))
        var events = 0
        let started = Date()
        let result = try adapter.run(
            "image_to_3d", input: ["image": ["path": .string(cutout.path)], "out_dir": .string(root.appendingPathComponent("out").path), "steps": 1, "seed": 3],
            cancellation: NativeCancellation(),
            emit: { frame in
                events += 1
                print("LAB \(String(format: "%.1f", Date().timeIntervalSince(started))) s \(frame)")
            })
        let files = result["files"]?.array?.compactMap(\.object) ?? []
        #expect(files.map { $0["mime"]?.string } == ["model/gltf-binary", "image/png"])
        #expect((result["objects"]?.number ?? 0) >= 1 && events >= 6)
        let glb = try Data(contentsOf: root.appendingPathComponent("out/scene.glb"))
        #expect(glb.prefix(4) == Data("glTF".utf8))
    }
}
