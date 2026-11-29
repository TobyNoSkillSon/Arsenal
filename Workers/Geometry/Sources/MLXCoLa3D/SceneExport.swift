// SPDX-License-Identifier: MIT
import CoreGraphics
import Foundation
import ImageIO
import simd
import UniformTypeIdentifiers

/// Scene output: one glTF node + mesh per object, all in one shared frame (glTF Y-up: TRELLIS's (x, y, z) → (x, z, −y)),
/// each with its own flat-coloured material so the objects read apart in any viewer.
public enum SceneExport {
    /// Distinct object colours (sRGB 0…1), cycled.
    public static let palette: [(Float, Float, Float)] = [
        (0.90, 0.45, 0.35), (0.35, 0.65, 0.90), (0.55, 0.80, 0.40), (0.95, 0.75, 0.30),
        (0.70, 0.50, 0.85), (0.35, 0.80, 0.75), (0.90, 0.55, 0.70), (0.65, 0.65, 0.65)
    ]

    public static func yUp(_ v: [Float]) -> [Float] {
        var out = v
        for i in 0..<(v.count / 3) { out[3 * i + 1] = v[3 * i + 2]; out[3 * i + 2] = -v[3 * i + 1] }
        return out
    }

    static func normals(_ v: [Float], _ f: [Int32]) -> [Float] {
        var n = [Float](repeating: 0, count: v.count)
        for t in 0..<(f.count / 3) {
            let a = Int(f[3 * t]), b = Int(f[3 * t + 1]), c = Int(f[3 * t + 2])
            let e1 = (v[3 * b] - v[3 * a], v[3 * b + 1] - v[3 * a + 1], v[3 * b + 2] - v[3 * a + 2])
            let e2 = (v[3 * c] - v[3 * a], v[3 * c + 1] - v[3 * a + 1], v[3 * c + 2] - v[3 * a + 2])
            let cross = (e1.1 * e2.2 - e1.2 * e2.1, e1.2 * e2.0 - e1.0 * e2.2, e1.0 * e2.1 - e1.1 * e2.0)
            for i in [a, b, c] { n[3 * i] += cross.0; n[3 * i + 1] += cross.1; n[3 * i + 2] += cross.2 }
        }
        for i in 0..<(v.count / 3) {
            let l = (n[3 * i] * n[3 * i] + n[3 * i + 1] * n[3 * i + 1] + n[3 * i + 2] * n[3 * i + 2]).squareRoot()
            if l > 1e-20 { n[3 * i] /= l; n[3 * i + 1] /= l; n[3 * i + 2] /= l } else { n[3 * i + 1] = 1 }
        }
        return n
    }

    /// objects: Y-up vertices [V*3] and faces [F*3] per object. Returns GLB bytes.
    public static func glb(_ objects: [(vertices: [Float], faces: [Int32])], names: [String]? = nil) throws -> Data {
        var bin = Data(), views: [[String: Any]] = [], accessors: [[String: Any]] = [], meshes: [[String: Any]] = []
        var nodes: [[String: Any]] = [], materials: [[String: Any]] = []
        func pad() { while bin.count % 4 != 0 { bin.append(0) } }
        func append<T>(_ values: [T], target: Int) -> Int {
            pad()
            let offset = bin.count
            values.withUnsafeBufferPointer { bin.append(Data(buffer: $0)) }
            views.append(["buffer": 0, "byteOffset": offset, "byteLength": bin.count - offset, "target": target])
            return views.count - 1
        }
        for (index, object) in objects.enumerated() {
            let v = object.vertices, f = object.faces, count = v.count / 3
            guard count > 0, !f.isEmpty, v.allSatisfy(\.isFinite), f.allSatisfy({ $0 >= 0 && Int($0) < count }) else {
                throw NSError(domain: "SceneExport", code: 1, userInfo: [NSLocalizedDescriptionKey: "Object \(index) has no valid geometry"])
            }
            var lo = [Float](repeating: .infinity, count: 3), hi = [Float](repeating: -.infinity, count: 3)
            for i in 0..<count { for a in 0..<3 { lo[a] = Swift.min(lo[a], v[3 * i + a]); hi[a] = Swift.max(hi[a], v[3 * i + a]) } }
            let position = append(v, target: 34962), normal = append(normals(v, f), target: 34962)
            let indices = append(f.map { UInt32($0) }, target: 34963)
            accessors.append(["bufferView": position, "componentType": 5126, "count": count, "type": "VEC3", "min": lo, "max": hi])
            accessors.append(["bufferView": normal, "componentType": 5126, "count": count, "type": "VEC3"])
            accessors.append(["bufferView": indices, "componentType": 5125, "count": f.count, "type": "SCALAR"])
            let c = palette[index % palette.count]
            materials.append([
                "name": "object \(index + 1)", "pbrMetallicRoughness": ["baseColorFactor": [c.0, c.1, c.2, 1], "metallicFactor": 0, "roughnessFactor": 0.8], "doubleSided": true
            ])
            let name = names?[index] ?? "object_\(index + 1)"
            meshes.append(["name": name, "primitives": [["attributes": ["POSITION": 3 * index, "NORMAL": 3 * index + 1], "indices": 3 * index + 2, "material": index, "mode": 4]]])
            nodes.append(["name": name, "mesh": index])
        }
        pad()
        let json: [String: Any] = [
            "asset": ["version": "2.0", "generator": "Arsenal CoLa3D"], "scene": 0, "scenes": [["nodes": Array(0..<nodes.count)]],
            "nodes": nodes, "meshes": meshes, "materials": materials, "accessors": accessors, "bufferViews": views,
            "buffers": [["byteLength": bin.count]]
        ]
        var text = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        while text.count % 4 != 0 { text.append(0x20) }
        var out = Data()
        func u32(_ x: Int) { var v = UInt32(x).littleEndian; withUnsafeBytes(of: &v) { out.append(contentsOf: $0) } }
        u32(0x4654_6C67); u32(2); u32(12 + 8 + text.count + 8 + bin.count)
        u32(text.count); u32(0x4E4F_534A); out.append(text)
        u32(bin.count); u32(0x004E_4942); out.append(bin)
        return out
    }

    /// Shaded preview of the Y-up scene, three-quarter view from the front, each object in its palette colour.
    public static func preview(_ objects: [(vertices: [Float], faces: [Int32])], size: Int = 768) throws -> Data {
        var points: [[SIMD3<Float>]] = []
        var lo = SIMD2<Float>(repeating: .infinity), hi = SIMD2<Float>(repeating: -.infinity)
        for object in objects {
            var p: [SIMD3<Float>] = []
            p.reserveCapacity(object.vertices.count / 3)
            for i in 0..<(object.vertices.count / 3) {
                let x = object.vertices[3 * i], y = object.vertices[3 * i + 1], z = object.vertices[3 * i + 2]
                // CoLa3D scenes face -Z in glTF axes (the picture's camera side), so the preview camera sits there.
                let h = -0.8253356 * x - 0.5646425 * z, d = 0.5646425 * x - 0.8253356 * z
                let q = SIMD3<Float>(h, 0.9553365 * y - 0.2955202 * d, 0.2955202 * y + 0.9553365 * d)
                lo = simd_min(lo, SIMD2(q.x, q.y)); hi = simd_max(hi, SIMD2(q.x, q.y)); p.append(q)
            }
            points.append(p)
        }
        let scale = Float(size) * 0.88 / Swift.max(hi.x - lo.x, hi.y - lo.y, 1e-6), center = (hi + lo) * 0.5
        var rgba = [UInt8](repeating: 0, count: size * size * 4), depth = [Float](repeating: -.infinity, count: size * size)
        for i in 0..<(size * size) { rgba[4 * i] = 18; rgba[4 * i + 1] = 18; rgba[4 * i + 2] = 20; rgba[4 * i + 3] = 255 }
        let light = simd_normalize(SIMD3<Float>(-0.4, 0.8, 0.6))
        for (index, object) in objects.enumerated() {
            let p = points[index].map { SIMD3(($0.x - center.x) * scale + Float(size) / 2, (center.y - $0.y) * scale + Float(size) / 2, $0.z) }
            let c = palette[index % palette.count]
            for t in 0..<(object.faces.count / 3) {
                let a = p[Int(object.faces[3 * t])], b = p[Int(object.faces[3 * t + 1])], d = p[Int(object.faces[3 * t + 2])]
                let world = points[index]
                let n = simd_cross(world[Int(object.faces[3 * t + 1])] - world[Int(object.faces[3 * t])], world[Int(object.faces[3 * t + 2])] - world[Int(object.faces[3 * t])])
                let len = simd_length(n)
                let shade = len > 0 ? 0.35 + 0.65 * Swift.abs(simd_dot(n / len, light)) : 0.35
                let x0 = Swift.max(0, Int(Swift.min(a.x, b.x, d.x))), x1 = Swift.min(size - 1, Int(Swift.max(a.x, b.x, d.x)) + 1)
                let y0 = Swift.max(0, Int(Swift.min(a.y, b.y, d.y))), y1 = Swift.min(size - 1, Int(Swift.max(a.y, b.y, d.y)) + 1)
                let area = (b.x - a.x) * (d.y - a.y) - (b.y - a.y) * (d.x - a.x)
                guard x0 <= x1, y0 <= y1, Swift.abs(area) > 1e-12 else { continue }
                for y in y0...y1 {
                    for x in x0...x1 {
                        let px = Float(x) + 0.5, py = Float(y) + 0.5
                        let w0 = ((b.x - px) * (d.y - py) - (b.y - py) * (d.x - px)) / area
                        let w1 = ((d.x - px) * (a.y - py) - (d.y - py) * (a.x - px)) / area
                        let w2 = 1 - w0 - w1
                        guard w0 >= 0, w1 >= 0, w2 >= 0 else { continue }
                        let z = w0 * a.z + w1 * b.z + w2 * d.z, o = y * size + x
                        guard z > depth[o] else { continue }
                        depth[o] = z
                        rgba[4 * o] = UInt8(Swift.min(255, c.0 * shade * 255)); rgba[4 * o + 1] = UInt8(Swift.min(255, c.1 * shade * 255))
                        rgba[4 * o + 2] = UInt8(Swift.min(255, c.2 * shade * 255))
                    }
                }
            }
        }
        let data = NSMutableData()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
            let image = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw NSError(domain: "SceneExport", code: 2) }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw NSError(domain: "SceneExport", code: 3) }
        return data as Data
    }
}
