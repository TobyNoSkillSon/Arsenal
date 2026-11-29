// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import Arsenal
import ArsenalCore

/// Bug note 2026-11-16T19-50-03: Make Music (ACE-Step 1.5) refused a long style prompt with song lyrics as "string too
/// long", still after the lyrics were cut in half. The style prompt was the field over: ACE-Step's schema capped it at 512
/// characters while every other music model takes 10000, and the window never said which field or by how much.
@Suite struct MakeMusicInputLengthTests {
    private static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    private static func schema(_ model: String) throws -> JSONObject {
        let url = repo.appendingPathComponent("models/\(model)/ops/generate_music.input.json")
        guard case .object(let object) = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: url)) else {
            throw ManifestError.invalid("\(model) generate_music input schema is not an object")
        }
        return object
    }

    /// A style prompt of about 1,500 characters, as long as a detailed producer's brief.
    private static let longStyle = String(
        repeating: "Cinematic alt-pop ballad, warm analog synth pads, brushed drums, deep sub bass, intimate breathy female lead, wide stereo backing choir. ",
        count: 11)

    /// A five-minute song: two verses, pre-choruses, three choruses, a bridge and an outro, about 4,000 characters.
    private static let fiveMinuteLyrics: String = {
        let verse = (1...8).map { "Line \($0) of the verse walks slowly through the streets we used to know at night\n" }.joined()
        let chorus = (1...6).map { "Hold on, hold on, the lights are burning down and we are singing \($0)\n" }.joined()
        let sections: [(String, String)] = [
            ("Verse 1", verse), ("Pre-Chorus", chorus), ("Chorus", chorus), ("Verse 2", verse), ("Pre-Chorus", chorus), ("Chorus", chorus),
            ("Bridge", verse), ("Chorus", chorus), ("Outro", chorus)
        ]
        let parts = ["[Intro]\n"] + sections.map { "[\($0.0)]\n" + $0.1 }
        return parts.joined(separator: "\n")
    }()

    @Test func aFullSongWithALongStylePromptPassesTheWindowsCheck() throws {
        #expect(Self.longStyle.count > 1_400 && Self.fiveMinuteLyrics.count > 3_500)
        let input: JSONObject = ["prompt": .string(Self.longStyle), "lyrics": .string(Self.fiveMinuteLyrics), "language": .string("en"), "duration": .number(300)]
        // The same check ToolSession.start runs before anything is sent.
        try OperationSchemaValidator.validate(.object(input), schema: .object(try Self.schema("ace-step-1.5")))
    }

    @Test func aceStepTakesTheSamePromptLengthAsTheOtherMusicModelsAndTheKind() throws {
        func limit(_ schema: JSONObject) -> Double? { schema["properties"]?.object?["prompt"]?.object?["maxLength"]?.number }
        let kind = Self.repo.appendingPathComponent("Resources/kinds/sound/ops/generate_music.input.json")
        guard case .object(let kindSchema) = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: kind)) else { Issue.record("kind schema"); return }
        #expect(limit(try Self.schema("ace-step-1.5")) == 10_000)
        #expect(limit(try Self.schema("ace-step-1.5")) == limit(kindSchema))
        for other in ["minimax-music3", "yue2-3b", "stable-audio-3-medium"] { #expect(limit(try Self.schema(other)) == 10_000) }
    }

    @Test func anOverlongPromptIsNamedWithItsCountAndLimit() throws {
        let input: JSONObject = ["prompt": .string(String(repeating: "a", count: 10_500)), "lyrics": .string(Self.fiveMinuteLyrics)]
        var raw = ""
        do {
            try OperationSchemaValidator.validate(.object(input), schema: .object(try Self.schema("ace-step-1.5")))
            Issue.record("A 10,500-character prompt passed")
        } catch { raw = TableController.message(error) }
        #expect(raw.contains("input.prompt: string too long (10500 characters, at most 10000)"))
        let length = try #require(LengthProblem(raw))
        #expect(length == LengthProblem(key: "prompt", count: 10_500, limit: 10_000, bytes: false))
        #expect(length.line(title: "Prompt") == "Prompt: 10,500 characters, 500 over the limit of 10,000.")
        // The window has a field of that key to show it under.
        let form = ToolForm(schema: try Self.schema("ace-step-1.5"), operation: "generate_music", output: "file")
        #expect(form.fields.contains { $0.key == "prompt" })
    }

    @Test func lengthProblemReadsOnlyTopLevelFieldsAndJoinedMessages() {
        let joined = "input.duration: outside maximum; input.lyrics: UTF-8 string too long (120000 bytes, at most 100000)"
        #expect(LengthProblem(joined) == LengthProblem(key: "lyrics", count: 120_000, limit: 100_000, bytes: true))
        #expect(LengthProblem(joined)?.line(title: "Lyrics") == "Lyrics: 120,000 bytes, 20,000 over the limit of 100,000.")
        // A nested path (a file object's path) is not a field the window shows.
        #expect(LengthProblem("input.audio.path: string too long (5000 characters, at most 4096)") == nil)
        // The old wording, without numbers, is not guessed at.
        #expect(LengthProblem("input.prompt: string too long") == nil)
    }
}
