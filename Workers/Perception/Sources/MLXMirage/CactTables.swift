// SPDX-License-Identifier: MIT
import Foundation

/// Reads the non-weight tables Mirage keeps only inside Cactus's `.cact` archive: the SentencePiece tokenizer dump,
/// the OCR reader's character table and a small calibration table. The archive's matrices are 2-bit/4-bit codebook
/// quantized; Arsenal never reads or expands them (the FP32 safetensors release is the weight source).
///
/// Layout (Cactus `export.py`): a 196-byte header (48 u32 + one f32), `codebook_len` f32 codebooks, then
/// `num_tensors` 44-byte records `u8 dtype, u8 ndim, u16 pad, u32 shape[4], u64 offset, u64 nbytes, u32 group, u32 bits`.
public struct CactArchive {
    public static let tag: UInt32 = 0x05E1_2A84
    public struct Record: Equatable {
        public let dtype: UInt8, shape: [Int], offset: Int, bytes: Int
    }
    public let data: Data
    public let records: [Record]

    public init(_ data: Data) throws {
        self.data = data
        guard data.count >= 196, Self.u32(data, 0) == Self.tag else { throw MirageError("Not a Cactus .cact archive.") }
        let count = Int(Self.u32(data, 4)), codebook = Int(Self.u32(data, 8))
        let directory = 196 + 4 * codebook
        guard count > 0, count < 100_000, directory + count * 44 <= data.count else { throw MirageError("Truncated .cact directory.") }
        records = try (0..<count).map { index in
            let at = directory + index * 44
            let ndim = Int(data[data.startIndex + at + 1])
            guard ndim <= 4 else { throw MirageError("Bad .cact record \(index).") }
            let shape = (0..<ndim).map { Int(Self.u32(data, at + 4 + 4 * $0)) }
            let offset = Int(Self.u64(data, at + 20)), bytes = Int(Self.u64(data, at + 28))
            guard offset >= 0, bytes >= 0, offset + bytes <= data.count else { throw MirageError("Bad .cact record \(index).") }
            return Record(dtype: data[data.startIndex + at], shape: shape, offset: offset, bytes: bytes)
        }
    }

    /// Raw bytes of one record.
    public func payload(_ index: Int) -> Data {
        let record = records[index]
        return data.subdata(in: (data.startIndex + record.offset)..<(data.startIndex + record.offset + record.bytes))
    }

    /// One FP32 record (dtype 2) as floats, refusing any other dtype or shape.
    public func floats(_ index: Int, shape: [Int]) throws -> [Float] {
        let record = records[index]
        guard record.dtype == 2, record.shape == shape, record.bytes == 4 * shape.reduce(1, *) else {
            throw MirageError("Unexpected .cact table at \(index): dtype \(record.dtype) shape \(record.shape).")
        }
        return payload(index).withUnsafeBytes { raw in (0..<(record.bytes / 4)).map { Float(bitPattern: raw.loadUnaligned(fromByteOffset: 4 * $0, as: UInt32.self).littleEndian) } }
    }

    static func u32(_ data: Data, _ at: Int) -> UInt32 {
        data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: UInt32.self).littleEndian }
    }
    static func u64(_ data: Data, _ at: Int) -> UInt64 {
        data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: UInt64.self).littleEndian }
    }
}

public struct MirageError: Error, CustomStringConvertible {
    public let description: String
    public init(_ description: String) { self.description = description }
}
