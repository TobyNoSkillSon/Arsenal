// SPDX-License-Identifier: MIT
import Foundation
import MLX
import IntegrationKit
import ArsenalWire
import ModelPrecision

/// Get-time preparation (`cast:mirage-v1`):
/// - `mirage.safetensors` (the maker's FP32 release) is cast tensor by tensor to FP16, leaving out the
///   training-only multi-token-prediction and naming heads, which the maker's own engine export also omits;
/// - from `mirage.cact` only the non-weight tables are copied into `mirage-tables.safetensors`: the SentencePiece
///   tokenizer dump (record 805), the OCR reader's character codepoints (804) and the Hadamard-MLP permutations
///   (226, 227). Its quantized matrices are never read or expanded;
/// - `config.json` is copied.
public enum MirageConversion {
    public static let recipe = "cast:mirage-v1"
    public static let cact = "mirage.cact"

    public static var conversion: NativeConversion {
        NativeConversion(recipe: recipe) { context, cancellation in
            let fm = FileManager.default
            try fm.createDirectory(at: context.destination, withIntermediateDirectories: true)
            for path in try NativeConversionContext.files(in: context.source) {
                try cancellation.check()
                let name = URL(fileURLWithPath: path).lastPathComponent
                if StoredNames.reserved.contains(name) { continue }
                let source = context.source.appendingPathComponent(path)
                switch name {
                case MirageWeights.checkpoint:
                    let archive = try TensorArchive(source)
                    let keys = archive.entries.keys.filter { !MirageWeights.trainingOnly($0) }.sorted()
                    _ = try StreamedPrecision.convert(
                        keys: keys,
                        read: { key in
                            try cancellation.check(); return try archive.array(key)
                        }, to: context.destination.appendingPathComponent(name), half: context.half, bits: nil, eligible: { _, _ in false })
                case cact:
                    try writeTables(from: Data(contentsOf: source, options: .mappedIfSafe), to: context.destination.appendingPathComponent(MirageWeights.tables))
                case "config.json":
                    try fm.copyItem(at: source, to: context.destination.appendingPathComponent(name))
                default:
                    continue
                }
            }
            guard fm.fileExists(atPath: context.destination.appendingPathComponent(MirageWeights.tables).path),
                fm.fileExists(atPath: context.destination.appendingPathComponent(MirageWeights.checkpoint).path)
            else { throw MirageError("Mirage source lacks mirage.safetensors or mirage.cact.") }
            return try context.receipt(cancellation: cancellation)
        }
    }

    /// The four tables, validated against the 806-record layout of the pinned archive.
    public static func tables(_ data: Data) throws -> [String: MLXArray] {
        let archive = try CactArchive(data)
        guard archive.records.count == 806, archive.records[805].dtype == 4 else { throw MirageError("Unexpected Mirage .cact layout.") }
        let characters = try archive.floats(804, shape: [306]).map { Int32($0) }
        let p1 = try archive.floats(226, shape: [512]).map { Int32($0) }, p2 = try archive.floats(227, shape: [512]).map { Int32($0) }
        guard Set(p1) == Set(0..<512), Set(p2) == Set(0..<512) else { throw MirageError("Mirage permutations are not permutations.") }
        let tokenizer = [UInt8](archive.payload(805))
        return [
            "tokenizer": MLXArray(tokenizer, [tokenizer.count]), "characters": MLXArray(characters, [306]),
            "hadamard_p1": MLXArray(p1, [512]), "hadamard_p2": MLXArray(p2, [512])
        ]
    }

    static func writeTables(from data: Data, to url: URL) throws {
        let writer = try TensorWriter(url)
        for (key, value) in try tables(data).sorted(by: { $0.key < $1.key }) { try writer.append(key, value) }
        try writer.finish()
    }
}
