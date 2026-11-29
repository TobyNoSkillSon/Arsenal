// SPDX-License-Identifier: MIT
import Foundation

/// Utonia's point serialization (`utonia/serialization`): z-order and Skilling Hilbert codes of integer grid coordinates,
/// plus their transposed (x↔y) variants. Batch is always 0 here, so the batch bits Utonia ORs above the code are zero.
public enum UtoniaSerialization {
    /// `int(grid_coord.max() + 1).bit_length()`.
    public static func depth(maxCoordinate: Int) -> Int { Int.bitWidth - (maxCoordinate + 1).leadingZeroBitCount }

    /// z-order: bit i of x, y, z lands at 3i+2, 3i+1, 3i (the maker's look-up-table `xyz2key`).
    public static func zOrder(_ x: Int, _ y: Int, _ z: Int, depth: Int) -> Int64 {
        var key: Int64 = 0
        for i in 0..<depth {
            key |= Int64((x >> i) & 1) << (3 * i + 2) | Int64((y >> i) & 1) << (3 * i + 1) | Int64((z >> i) & 1) << (3 * i)
        }
        return key
    }

    /// Hilbert index (Skilling 2004, as in numpy-hilbert-curve's `encode`), num_dims 3, num_bits = depth.
    public static func hilbert(_ x: Int, _ y: Int, _ z: Int, depth: Int) -> Int64 {
        let nb = depth
        // Bit position b (0 = most significant of nb) of coordinate d is integer bit nb-1-b of g[d]; no allocation per point.
        let full = (UInt32(1) << UInt32(nb)) &- 1
        var g: (UInt32, UInt32, UInt32) = (UInt32(x) & full, UInt32(y) & full, UInt32(z) & full)
        func get(_ d: Int) -> UInt32 { d == 0 ? g.0 : d == 1 ? g.1 : g.2 }
        for bit in 0..<nb {
            let shift = UInt32(nb - 1 - bit), low = (UInt32(1) << shift) &- 1 // the positions after `bit`
            for dim in 0..<3 {
                let on = (get(dim) >> shift) & 1 == 1
                if on { g.0 ^= low } // bit on: invert dimension 0's lower bits
                let flip = on ? 0 : (g.0 ^ get(dim)) & low // bit off: exchange them with dimension 0's
                switch dim {
                case 0: break // g.0 ^ g.0 is zero
                case 1: g.1 ^= flip; g.0 ^= flip
                default: g.2 ^= flip; g.0 ^= flip
                }
            }
        }
        // swapaxes → bit-major sequence, Gray → binary (prefix XOR), most significant first.
        var code: Int64 = 0, running: UInt32 = 0, i = 0
        let total = nb * 3
        for b in 0..<nb {
            let shift = UInt32(nb - 1 - b)
            for d in 0..<3 {
                running ^= (get(d) >> shift) & 1
                code |= Int64(running) << (total - 1 - i)
                i += 1
            }
        }
        return code
    }

    public static func code(_ order: UtoniaOrder, _ x: Int, _ y: Int, _ z: Int, depth: Int) -> Int64 {
        switch order {
        case .z: return zOrder(x, y, z, depth: depth)
        case .zTrans: return zOrder(y, x, z, depth: depth)
        case .hilbert: return hilbert(x, y, z, depth: depth)
        case .hilbertTrans: return hilbert(y, x, z, depth: depth)
        }
    }

    /// `argsort(code)` for one order over grid coordinates [n*3] (codes are unique: grid coordinates are unique).
    public static func order(_ order: UtoniaOrder, grid: [Int32], depth: Int) -> [Int32] {
        let n = grid.count / 3
        var keyed = [(Int64, Int32)](); keyed.reserveCapacity(n)
        for i in 0..<n { keyed.append((code(order, Int(grid[3 * i]), Int(grid[3 * i + 1]), Int(grid[3 * i + 2]), depth: depth), Int32(i))) }
        keyed.sort { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
        return keyed.map(\.1)
    }
}
