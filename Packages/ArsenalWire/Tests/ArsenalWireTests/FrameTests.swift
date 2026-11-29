// SPDX-License-Identifier: MIT
import Testing
import Foundation
@testable import ArsenalWire
@Test func rawJSONKeepsByteDistinctLabelsAndNumbers() throws {
    let raw = Data("{\"answers\":{\"é\":1,\"e\\u0301\":2},\"id\":7,\"ok\":true,\"usage\":{\"x\":0.1234567890123456789}}".utf8)
    let body = try RawJSONObject.removing(["id", "ok"], from: raw)
    #expect(String(decoding: body, as: UTF8.self) == "{\"answers\":{\"é\":1,\"e\\u0301\":2},\"usage\":{\"x\":0.1234567890123456789}}")
    #expect(try RawJSONObject.member("answers", from: raw) == Data("{\"é\":1,\"e\\u0301\":2}".utf8))
}
