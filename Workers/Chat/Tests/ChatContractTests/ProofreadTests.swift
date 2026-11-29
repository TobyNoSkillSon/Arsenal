// SPDX-License-Identifier: MIT
import Foundation
import Testing
import ChatContract

struct ProofreadTests {
    let chunk = "Doradzałem inżynierowi, który prowadzi wdrożenie AI.\nprompty sprawdzam na zadaniach\n"

    @Test func cleanReplyKeepsVerbatimFlags() {
        let reply =
            #"{"flags": [{"quote": "prompty sprawdzam na zadaniach", "problem": "kalka", "rewrite": "prompty testuję na zestawie zadań"}], "naturalness": 6, "verdict": "Kilka kalek."}"#
        let part = Proofread.parse(reply: reply, chunk: chunk)
        #expect(part.flags.count == 1); #expect(part.flags[0].verbatim); #expect(part.naturalness == 6); #expect(!part.salvaged)
    }
    @Test func unchangedRewriteAndPlaceholderQuoteAreDropped() {
        // Seen in the 8 Nov calibration: a "rewrite" equal to its quote, and the prompt's own placeholder echoed back.
        let reply =
            #"{"flags": [{"quote": "Doradzałem inżynierowi", "problem": "x", "rewrite": "Doradzałem inżynierowi"}, {"quote": "dokładny fragment", "problem": "y", "rewrite": "z"}], "naturalness": 8, "verdict": ""}"#
        let part = Proofread.parse(reply: reply, chunk: chunk)
        #expect(part.flags.count == 1); #expect(part.flags[0].quote == "dokładny fragment"); #expect(!part.flags[0].verbatim)
    }
    @Test func malformedReplySalvagesCompleteFlags() {
        // A missing comma between objects and a cut-off tail, as in the first Sportano CV run.
        let reply =
            #"Oto ocena: {"flags": [{"quote": "prompty sprawdzam", "problem": "a", "rewrite": "prompty testuję"} {"quote": "który prowadzi", "problem": "b", "rewrite": "prowadzącemu"}, {"quote": "cut"#
        let part = Proofread.parse(reply: reply, chunk: chunk)
        #expect(part.salvaged); #expect(part.flags.map(\.quote) == ["prompty sprawdzam", "który prowadzi"]); #expect(part.naturalness == nil)
    }
    @Test func outOfRangeScoreIsNull() {
        let part = Proofread.parse(reply: #"{"flags": [], "naturalness": 70, "verdict": "ok"}"#, chunk: chunk)
        #expect(part.naturalness == nil); #expect(part.flags.isEmpty)
    }
    @Test func noJSONIsSalvagedEmpty() {
        let part = Proofread.parse(reply: "Tekst jest poprawny.", chunk: chunk)
        #expect(part.salvaged); #expect(part.flags.isEmpty)
    }
    @Test func chunksSplitAtLinesAndKeepSpacingAsWritten() {
        let text = (0..<200).map { "linia numer \($0) ." }.joined(separator: "\n")
        let parts = Proofread.chunks(text, limit: 500)
        #expect(parts.count > 1); #expect(parts.allSatisfy { $0.count <= 520 })
        // A space before a full stop is a punctuation error to flag, so the worker keeps it.
        #expect(parts[0].contains(" .")); #expect(parts.joined().split(separator: "\n").count == 200)
    }
    @Test func crlfAndCRAreLineBreaks() {
        let text = (0..<100).map { "zdanie \($0)" }.joined(separator: "\r\n") + "\rostatnie"
        let parts = Proofread.chunks(text, limit: 300)
        #expect(parts.count > 1); #expect(parts.allSatisfy { $0.count <= 320 }); #expect(parts.allSatisfy { !$0.contains("\r") })
    }
    @Test func aLongSingleLineSplitsAtSentencesThenWords() {
        let line = (0..<400).map { "To jest zdanie numer \($0)." }.joined(separator: " ")
        let parts = Proofread.chunks(line, limit: 500)
        #expect(parts.count > 10); #expect(parts.allSatisfy { $0.count <= 501 })
        #expect(parts.allSatisfy { $0.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix(".") })
        let words = String(repeating: "słowo ", count: 400)
        #expect(Proofread.chunks(words, limit: 300).allSatisfy { $0.count <= 301 })
    }
    @Test func aStrayClosingBraceBeforeTheFirstOpeningDoesNotCrash() {
        let part = Proofread.parse(reply: #"Ocena}: {"flags": [{"quote": "prompty spr"#, chunk: chunk)
        #expect(part.salvaged); #expect(part.flags.isEmpty)
    }
    @Test func salvageKeepsACompleteVerdictAndFlagsAreCapped() {
        let reply =
            #"{"flags": [{"quote": "a b", "problem": "p", "rewrite": "c"} {"quote": "d e", "problem": "p", "rewrite": "f"}], "naturalness": 7, "verdict": "Prawie dobrze."}"#
        let part = Proofread.parse(reply: reply, chunk: "a b d e", maxFlags: 1)
        #expect(part.salvaged); #expect(part.verdict == "Prawie dobrze."); #expect(part.naturalness == 7); #expect(part.flags.count == 1)
    }
    @Test func mergeTakesLowestScoreAndKeepsOrder() {
        let a = Proofread.parse(reply: #"{"flags": [{"quote": "q1", "problem": "p", "rewrite": "r1"}], "naturalness": 9, "verdict": "A."}"#, chunk: "q1")
        let b = Proofread.parse(reply: #"{"flags": [{"quote": "q2", "problem": "p", "rewrite": "r2"}], "naturalness": 5, "verdict": "B."}"#, chunk: "q2")
        let out = Proofread.merge([a, b], language: "pl", promptTokens: 10, completionTokens: 4)
        #expect((out["flags"] as? [[String: Any]])?.compactMap { $0["quote"] as? String } == ["q1", "q2"])
        #expect(out["naturalness"] as? Double == 5); #expect(out["verdict"] as? String == "A. B."); #expect(out["chunks"] as? Int == 2)
    }
    @Test func requestValidation() throws {
        #expect(throws: (any Error).self) { try Proofread.Request([:]) }
        #expect(throws: (any Error).self) { try Proofread.Request(["text": "  "]) }
        #expect(throws: (any Error).self) { try Proofread.Request(["text": "Hello", "language": "en"]) }
        let r = try Proofread.Request(["text": "Tekst."])
        #expect(r.language == "pl"); #expect(r.maxFlags == 12)
        #expect(Proofread.prompt(language: "pl", maxFlags: 5, text: "X").hasSuffix("X"))
        #expect(Proofread.prompt(language: "pl", maxFlags: 5, text: "X").contains("Najwyżej 5 uwag"))
    }
}
