// SPDX-License-Identifier: Apache-2.0
// The GLB scene of HairDeck's image pipeline (hairdeck/infer/glb.py, vis/head_proxy.py): the cards as one mesh with
// per-card UVs and colours, a grey head proxy and the spring-bone chains as orange tubes, y up, face toward +z, metres.
import Foundation

public struct HairDeckMesh: Sendable {
    public var positions: [Float] = []
    public var faces: [UInt32] = []
    public var uvs: [Float]?
    public var colors: [UInt8]? // RGBA per vertex
    public var normals: [Float]?
    public var name: String
    public var baseColor: [Double]
    public var metallic: Double = 0
    public var roughness: Double
    public var doubleSided = false
    public var vertexCount: Int { positions.count / 3 }
    public init(name: String, baseColor: [Double], roughness: Double) { self.name = name; self.baseColor = baseColor; self.roughness = roughness }

    mutating func append(_ v: [[Double]], _ f: [[Int]]) {
        let off = UInt32(vertexCount)
        for p in v { positions += p.map(Float.init) }
        for t in f { faces += t.map { off + UInt32($0) } }
    }
}

public enum HairDeckScene {
    /// Canonical head of the head frame (`data/head_frame_train.npz` of hyz317/HairDeck @ 7d2e07c): face width W and the
    /// face-top anchor O.
    public static let headW = 0.12759823777166274
    public static let headO: [Double] = [-2.228594313152571e-08, 0.4790549478264301, 0.025801452799668806]

    /// Per-card brightness 0.78...1 so neighbouring cards stay visible (upstream draws it from numpy's seeded normal;
    /// this is a fixed deterministic sequence with the same mean and spread, a cosmetic difference).
    static func brightness(_ j: Int) -> Double {
        var s = UInt64(j &+ 1) &* 0x9E3779B97F4A7C15
        func next() -> Double { s ^= s >> 33; s = s &* 0xff51afd7ed558ccd; s ^= s >> 33; return Double(s >> 11) / Double(1 << 53) }
        let u1 = max(next(), 1e-12), u2 = next()
        let g = sqrt(-2 * log(u1)) * cos(2 * Double.pi * u2)
        return min(max(0.93 + 0.07 * g, 0.78), 1)
    }

    /// `hair_trimesh`: cards with at least 3 points, degenerate faces dropped, UVs, COLOR_0 = brightness (times the
    /// card's colours along it when given, base colour white), else the base colour is the hair colour.
    public static func hairMesh(_ cards: [HairDeckCard], hairColor: [Double], cardColors: [[[Double]]]?) -> HairDeckMesh? {
        let base = cardColors == nil ? hairColor.map(HairDeckCards.srgbToLinear) : [1, 1, 1]
        var m = HairDeckMesh(name: "hair", baseColor: base + [1], roughness: 0.75)
        m.doubleSided = true
        var uvs: [Float] = [], cols: [UInt8] = []
        for (j, card) in cards.enumerated() where card.points.count >= 3 {
            let v = HairDeckCards.vertices(card)
            let f = HairDeckCards.ringFaces(card.points.count).filter { t in
                let a = v[t[0]], b = v[t[1]], c = v[t[2]]
                let n = HairDeckCards.cross((0..<3).map { b[$0] - a[$0] }, (0..<3).map { c[$0] - a[$0] })
                return HairDeckCards.dot(n, n).squareRoot() > 1e-14
            }
            guard !f.isEmpty else { continue } // a card of zero width and length: nothing to draw
            m.append(v, f)
            uvs += HairDeckCards.uv(card).flatMap { $0.map(Float.init) }
            let k = brightness(j)
            let rgb =
                cardColors.map { HairDeckCards.vertexColors(card, colors: $0[j]).map { $0.map { HairDeckCards.srgbToLinear(min(max($0, 0), 1)) * k } } }
                ?? Array(repeating: [k, k, k], count: v.count)
            for c in rgb { cols += c.map { UInt8(min(max($0 * 255 + 0.5, 0), 255)) } + [255] }
        }
        guard m.vertexCount > 0, !m.faces.isEmpty else { return nil }
        m.uvs = uvs; m.colors = cols
        return m
    }

    /// Icosphere (icosahedron, `subdivisions` midpoint subdivisions, projected to the unit sphere).
    public static func icosphere(_ subdivisions: Int) -> ([[Double]], [[Int]]) {
        let t = (1 + 5.0.squareRoot()) / 2
        var v: [[Double]] = [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]
        ].map(HairDeckCards.unit)
        var f = [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
        ]
        for _ in 0..<subdivisions {
            var cache: [Int: Int] = [:], next: [[Int]] = []
            func mid(_ a: Int, _ b: Int) -> Int {
                let key = min(a, b) * 1_000_000 + max(a, b)
                if let i = cache[key] { return i }
                v.append(HairDeckCards.unit((0..<3).map { (v[a][$0] + v[b][$0]) / 2 }))
                cache[key] = v.count - 1
                return v.count - 1
            }
            for tri in f {
                let a = mid(tri[0], tri[1]), b = mid(tri[1], tri[2]), c = mid(tri[2], tri[0])
                next += [[tri[0], a, c], [tri[1], b, a], [tri[2], c, b], [a, b, c]]
            }
            f = next
        }
        return (v, f)
    }

    /// `head_proxy`: icosphere 4 with radii (0.405, 0.5, 0.5) W centred 0.1 W above and 0.2 W behind the face centre,
    /// smooth normals.
    public static func headMesh() -> HairDeckMesh {
        let (v, f) = icosphere(4), w = headW
        let centre = [headO[0], headO[1] - 0.547 * w + 0.10 * w, headO[2] - 0.2 * w]
        let r = [0.405 * w, 0.5 * w, 0.5 * w]
        var m = HairDeckMesh(name: "head", baseColor: [0.42, 0.42, 0.42, 1], roughness: 0.9)
        m.append(v.map { p in (0..<3).map { p[$0] * r[$0] + centre[$0] } }, f)
        m.normals = v.flatMap { p in HairDeckCards.unit((0..<3).map { p[$0] / r[$0] }).map(Float.init) }
        return m
    }

    /// `chain_trimesh`: a tube (8 sides) along every bone and a sphere at every joint, orange.
    public static func chainMesh(_ chains: [HairDeckCards.Chain], radius: Double = 0.0022) -> HairDeckMesh? {
        var m = HairDeckMesh(name: "spring_chains", baseColor: [0.95, 0.30, 0.03, 1], roughness: 0.6)
        let (sv, sf) = icosphere(1)
        for c in chains {
            for (a, b) in zip(c.joints.dropLast(), c.joints.dropFirst()) {
                let axis = (0..<3).map { b[$0] - a[$0] }
                let len = HairDeckCards.dot(axis, axis).squareRoot()
                guard len > 1e-6 else { continue }
                let z = axis.map { $0 / len }
                let helper: [Double] = abs(z[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]
                let x = HairDeckCards.unit(HairDeckCards.cross(helper, z)), y = HairDeckCards.cross(z, x)
                var v: [[Double]] = [], f: [[Int]] = []
                for end in [a, b] {
                    for k in 0..<8 {
                        let th = 2 * Double.pi * Double(k) / 8
                        v.append((0..<3).map { end[$0] + radius * (cos(th) * x[$0] + sin(th) * y[$0]) })
                    }
                }
                v.append(a); v.append(b)
                for k in 0..<8 {
                    let k1 = (k + 1) % 8
                    f += [[k, k1, 8 + k1], [k, 8 + k1, 8 + k], [16, k1, k], [17, 8 + k, 8 + k1]]
                }
                m.append(v, f)
            }
            for q in c.joints { m.append(sv.map { p in (0..<3).map { q[$0] + 1.9 * radius * p[$0] } }, sf) }
        }
        return m.vertexCount > 0 && !m.faces.isEmpty ? m : nil
    }

    /// A glTF 2.0 binary with one node per mesh (PBR metallic-roughness materials; COLOR_0 as normalised bytes).
    /// Refuses a mesh without triangles or with indices out of range (an invalid primitive) and non-finite numbers
    /// (JSON cannot hold them).
    public static func glb(_ meshes: [HairDeckMesh]) throws -> Data {
        for mesh in meshes {
            guard !mesh.faces.isEmpty, mesh.faces.count % 3 == 0, mesh.vertexCount > 0, mesh.faces.allSatisfy({ Int($0) < mesh.vertexCount }) else {
                throw HairDeckError("The \(mesh.name) mesh has no valid triangles.", code: "invalid_mesh")
            }
            let numbers = mesh.positions + (mesh.uvs ?? []) + (mesh.normals ?? [])
            guard numbers.allSatisfy(\.isFinite), (mesh.baseColor + [mesh.metallic, mesh.roughness]).allSatisfy(\.isFinite) else {
                throw HairDeckError("The \(mesh.name) mesh has non-finite values.", code: "non_finite_output")
            }
        }
        var bin = Data(), views: [[String: Any]] = [], accessors: [[String: Any]] = []
        func pad() { while bin.count % 4 != 0 { bin.append(0) } }
        func view(_ d: Data, target: Int) -> Int {
            pad()
            views.append(["buffer": 0, "byteOffset": bin.count, "byteLength": d.count, "target": target])
            bin.append(d)
            return views.count - 1
        }
        func floats(_ a: [Float], width: Int, type: String, bounds: Bool) -> Int {
            let d = a.withUnsafeBufferPointer { Data(buffer: $0) }
            var acc: [String: Any] = ["bufferView": view(d, target: 34962), "componentType": 5126, "count": a.count / width, "type": type]
            if bounds {
                acc["min"] = (0..<width).map { k in stride(from: k, to: a.count, by: width).map { a[$0] }.min() ?? 0 }
                acc["max"] = (0..<width).map { k in stride(from: k, to: a.count, by: width).map { a[$0] }.max() ?? 0 }
            }
            accessors.append(acc)
            return accessors.count - 1
        }
        var gltfMeshes: [[String: Any]] = [], materials: [[String: Any]] = [], nodes: [[String: Any]] = []
        for mesh in meshes {
            var attributes: [String: Int] = ["POSITION": floats(mesh.positions, width: 3, type: "VEC3", bounds: true)]
            if let n = mesh.normals { attributes["NORMAL"] = floats(n, width: 3, type: "VEC3", bounds: false) }
            if let uv = mesh.uvs { attributes["TEXCOORD_0"] = floats(uv, width: 2, type: "VEC2", bounds: false) }
            if let c = mesh.colors {
                accessors.append(["bufferView": view(Data(c), target: 34962), "componentType": 5121, "normalized": true, "count": c.count / 4, "type": "VEC4"])
                attributes["COLOR_0"] = accessors.count - 1
            }
            let idx = mesh.faces.withUnsafeBufferPointer { Data(buffer: $0) }
            accessors.append(["bufferView": view(idx, target: 34963), "componentType": 5125, "count": mesh.faces.count, "type": "SCALAR"])
            materials.append([
                "name": mesh.name, "doubleSided": mesh.doubleSided,
                "pbrMetallicRoughness": ["baseColorFactor": mesh.baseColor, "metallicFactor": mesh.metallic, "roughnessFactor": mesh.roughness]
            ])
            gltfMeshes.append(["name": mesh.name, "primitives": [["attributes": attributes, "indices": accessors.count - 1, "material": materials.count - 1, "mode": 4]]])
            nodes.append(["name": mesh.name, "mesh": gltfMeshes.count - 1])
        }
        pad()
        let json: [String: Any] = [
            "asset": ["version": "2.0", "generator": "Arsenal HairDeck"], "scene": 0, "scenes": [["nodes": Array(0..<nodes.count)]],
            "nodes": nodes, "meshes": gltfMeshes, "materials": materials, "accessors": accessors, "bufferViews": views,
            "buffers": [["byteLength": bin.count]]
        ]
        var text = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        while text.count % 4 != 0 { text.append(0x20) }
        var out = Data()
        func u32(_ v: Int) { var x = UInt32(v).littleEndian; out.append(Data(bytes: &x, count: 4)) }
        u32(0x4654_6C67); u32(2); u32(12 + 8 + text.count + 8 + bin.count)
        u32(text.count); u32(0x4E4F_534A); out.append(text)
        u32(bin.count); u32(0x004E_4942); out.append(bin)
        return out
    }
}
