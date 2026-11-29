import Foundation
import IntegrationKit
import MLX
import Testing
import ArsenalWire
@testable import EmbedWorker

// Default suite: the plan only (no inference).

@Test func rerankSharedLengthStopsAtTheFirstDifferenceAndLeavesEveryPromptAToken() {
    let reference = [1, 2, 3, 4, 5]
    // A document's first token can merge with the space before it, so the run stops where the token IDs differ.
    #expect(RerankPlan.sharedLength(reference: reference, prompts: [[1, 2, 3, 4, 9, 9], [1, 2, 3, 4, 5, 7]]) == 4)
    #expect(RerankPlan.sharedLength(reference: reference, prompts: [[1, 2, 3, 4, 5, 7, 8]]) == 5)
    // A prompt that lies wholly inside the reference keeps its last token to score.
    #expect(RerankPlan.sharedLength(reference: reference, prompts: [[1, 2, 3]]) == 2)
    #expect(RerankPlan.sharedLength(reference: reference, prompts: [[8, 2, 3]]) == 0)
    // The split does not depend on which other documents share the request.
    let a = [1, 2, 3, 4, 5, 6], b = [1, 2, 3, 4, 5, 9, 9, 9]
    #expect(RerankPlan.sharedLength(reference: reference, prompts: [a]) == RerankPlan.sharedLength(reference: reference, prompts: [a, b]))
}

@Test func rerankBatchesAreLongestFirstWithinTheTokenBudget() {
    let lengths = [10, 300, 40, 300, 20, 5000]
    let batches = RerankPlan.batches(lengths: lengths, budget: 640, maxRows: 64)
    #expect(batches.flatMap { $0 }.sorted() == Array(lengths.indices))
    #expect(batches[0] == [5]) // longer than the budget: alone
    #expect(batches[1] == [1, 3]) // ties keep input order
    for batch in batches where batch.count > 1 {
        #expect((batch.map { lengths[$0] }.max() ?? 0) * batch.count <= 640)
    }
    #expect(RerankPlan.batches(lengths: Array(repeating: 1, count: 130), budget: 8192, maxRows: 64).map(\.count) == [64, 64, 2])
}

@Test func rerankBatchesCountEachRowsCopyOfTheSharedPrefix() {
    // 415 shared tokens with documents cut to 640: the prefix cap never binds, batches are unchanged.
    let ads = (0..<128).map { 40 + ($0 * 37) % 600 }
    #expect(RerankPlan.batches(lengths: ads, budget: 2048, maxRows: 64, prefix: 415) == RerankPlan.batches(lengths: ads, budget: 2048, maxRows: 64))
    // A long query with many short documents: rows × (prefix + width) stays within the attention budget.
    let short = Array(repeating: 8, count: 200)
    let batches = RerankPlan.batches(lengths: short, budget: 2048, maxRows: 64, prefix: 8000)
    #expect(batches.flatMap { $0 }.sorted() == Array(short.indices))
    #expect(batches.allSatisfy { (8000 + 8) * $0.count <= RerankPlan.attentionBudget })
    // A prefix past the budget still runs, one row per batch.
    #expect(RerankPlan.batches(lengths: [5, 5], budget: 2048, maxRows: 64, prefix: 40000).map(\.count) == [1, 1])
}

@Test func rerankFastPathIsTheDefaultAndStockStaysSelectable() {
    #expect(TextRetrievalAdapter.fastPathSelected([:]))
    #expect(TextRetrievalAdapter.fastPathSelected(["ARSENAL_RERANK_PATH": "fast"]))
    #expect(!TextRetrievalAdapter.fastPathSelected(["ARSENAL_RERANK_PATH": "stock"]))
}

// Opt-in (heavy): fast path against the stock path on a small random checkpoint.

@Suite(.serialized) struct RerankFastPathGPUTests {
    private func adapter() throws -> (TextRetrievalAdapter, URL) {
        NativeRuntime.prepare(); setenv("ARSENAL_NATIVE_LAB", "1", 1)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-rerank-fast-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data("id = \"qwen3-reranker-8b\"\n".utf8).write(to: root.appendingPathComponent("model.toml"))
        try Data(
            """
            {"model_type":"qwen3","hidden_size":128,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":256,"rms_norm_eps":0.000001,"vocab_size":512,"tie_word_embeddings":false,"max_position_embeddings":40960}
            """.utf8
        ).write(to: root.appendingPathComponent("config.json"))
        let adapter = TextRetrievalAdapter()
        try adapter.load(
            NativeLoadContext(["model_dir": .string(root.path), "weights_dir": .string(root.path), "dtype": "fp16", "config": ["random_weights": true]]),
            cancellation: NativeCancellation())
        return (adapter, root)
    }

    private func scores(_ adapter: TextRetrievalAdapter, query: String, documents: [String], instruction: String = "Judge it") throws -> [Double] {
        let result = try adapter.run(
            "rerank", input: ["query": .string(query), "instruction": .string(instruction), "documents": .array(documents.map { .string($0) })],
            cancellation: NativeCancellation(), emit: { _ in })
        var out = [Double](repeating: .nan, count: documents.count)
        for item in result["results"]?.array ?? [] { out[Int(item["index"]!.number!)] = item["relevance_score"]!.number! }
        return out
    }

    @Test(.heavy) func fastPathMatchesStockAcrossBatchesPrefixReuseAndQueryChanges() throws {
        let (adapter, root) = try adapter()
        defer { adapter.unload(); try? FileManager.default.removeItem(at: root) }
        #expect(adapter.fastRerank == (ProcessInfo.processInfo.environment["ARSENAL_RERANK_PATH"] != "stock")) // default on
        let documents = ["", "a", "short ad", String(repeating: "long requirements line ", count: 30), "ogłoszenie: Python, LLM, RAG", "x y z"]
        adapter.fastRerank = false
        let stock = try scores(adapter, query: "profile one", documents: documents)
        let stockOther = try scores(adapter, query: "profile two", documents: documents)
        adapter.fastRerank = true
        adapter.rerankBudget = 64 // several batches, the longest alone
        let fast = try scores(adapter, query: "profile one", documents: documents)
        let cached = try #require(adapter.prefixState)
        let again = try scores(adapter, query: "profile one", documents: Array(documents.reversed()))
        // Reused, not recomputed: a recompute would match the ids too, so the cached arrays themselves must be the same
        // objects (MLXArray is a class).
        let reused = try #require(adapter.prefixState)
        #expect(!cached.keys.isEmpty && reused.keys.count == cached.keys.count && reused.values.count == cached.values.count)
        #expect(zip(reused.keys, cached.keys).allSatisfy { $0 === $1 } && zip(reused.values, cached.values).allSatisfy { $0 === $1 })
        let other = try scores(adapter, query: "profile two", documents: documents)
        #expect(adapter.prefixState?.ids != cached.ids) // a changed query never reuses the old state
        let instructed = try scores(adapter, query: "profile two", documents: documents, instruction: "Another")
        adapter.fastRerank = false
        let stockInstructed = try scores(adapter, query: "profile two", documents: documents, instruction: "Another")
        func gap(_ a: [Double], _ b: [Double]) -> Double { zip(a, b).map { abs($0 - $1) }.max() ?? .infinity }
        #expect(gap(fast, stock) < 2e-3, "fast vs stock \(gap(fast, stock))")
        #expect(gap(Array(again.reversed()), fast) < 2e-3)
        #expect(gap(other, stockOther) < 2e-3)
        #expect(gap(instructed, stockInstructed) < 2e-3)
        #expect(gap(other, stock) > 0) // the queries really differ
        // One document alone scores as it does inside a batch.
        adapter.fastRerank = true; adapter.rerankBudget = 8192
        for (index, document) in documents.enumerated() {
            #expect(abs(try scores(adapter, query: "profile one", documents: [document])[0] - fast[index]) < 2e-3)
        }
    }

    @Test(.heavy) func lastLayerPruningMatchesTheFullLastLayer() throws {
        let (adapter, root) = try adapter()
        defer { adapter.unload(); try? FileManager.default.removeItem(at: root) }
        let documents = ["one", "two words", String(repeating: "three ", count: 12)]
        adapter.fastRerank = true
        adapter.pruneLastLayer = false
        let full = try scores(adapter, query: "q", documents: documents)
        adapter.pruneLastLayer = true
        let pruned = try scores(adapter, query: "q", documents: documents)
        #expect(zip(full, pruned).allSatisfy { abs($0 - $1) < 2e-3 })
    }
}
