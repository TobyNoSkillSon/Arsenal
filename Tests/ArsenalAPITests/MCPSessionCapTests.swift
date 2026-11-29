// SPDX-License-Identifier: MIT
import Foundation
import Testing
@testable import ArsenalCore
import MCP
@testable import ArsenalAPI

// Feedback r-zfd8e5: agents that quit without DELETE left sessions counted as live for an hour, so the 32-session cap
// refused new clients. At the cap Arsenal now frees only the least recently used session idle five minutes with no
// request or running job of its own; the one-hour expiry is unchanged.
// Later the cap refused again with every session "in use" because each live agent's standing GET stream counted as
// work. A stream alone no longer shields a session at the cap, the cap is 256, and the refusal names the clients.

extension APIRouter {
    @discardableResult
    func installSessionForCapTest(_ id: String, idleFor seconds: TimeInterval, now: Date, requester: String = "Cap test") async throws -> MCPSession {
        var session = try await makeMCPSession(requester: requester)
        session.touched = now.addingTimeInterval(-seconds); mcpSessions[id] = session
        return session
    }
    func markSessionBusyForCapTest(_ key: UUID) { mcpSessionActivity[key, default: 0] += 1 }
    func markSessionStreamingForCapTest(_ key: UUID) { mcpSessionStreams[key, default: 0] += 1 }
    /// Fills the cap with sessions used `idleFor` seconds ago, leaving `room` slots.
    func fillSessionsForCapTest(leaving room: Int, idleFor seconds: TimeInterval, now: Date, prefix: String = "recent") async throws {
        for index in 0..<(Self.mcpSessionLimit - mcpSessions.count - room) { try await installSessionForCapTest("\(prefix)-\(index)", idleFor: seconds, now: now) }
    }
    func setPendingSessionsForCapTest(_ count: Int) { mcpPendingSessions = count }
}

private func initialize(_ transport: StatefulHTTPServerTransport) async -> MCP.HTTPResponse {
    let body = Data(
        #"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"cap-test","version":"1"}}}"#.utf8)
    return await transport.handleRequest(
        .init(method: "POST", headers: ["Content-Type": "application/json", "Accept": "application/json, text/event-stream"], body: body, path: "/mcp"))
}

@Test func mcpCapFreesTheOldestIdleSessionAndAdmitsTheNewOne() async throws {
    let router = APIRouter(service: StubModelsService(), support: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-" + UUID().uuidString))
    let now = Date()
    try await router.fillSessionsForCapTest(leaving: 3, idleFor: 30, now: now)
    try await router.installSessionForCapTest("idle-newer", idleFor: 900, now: now)
    try await router.installSessionForCapTest("idle-oldest", idleFor: 1800, now: now)
    let busy = try await router.installSessionForCapTest("idle-but-requesting", idleFor: 3000, now: now)
    await router.markSessionBusyForCapTest(busy.key)
    #expect(await router.mcpSessions.count == APIRouter.mcpSessionLimit)

    try await router.admitMCPSession(now: now)
    let left = await router.mcpSessions
    #expect(left.count == APIRouter.mcpSessionLimit - 1)
    #expect(left["idle-oldest"] == nil)
    #expect(left["idle-newer"] != nil && left["idle-but-requesting"] != nil)

    // The freed slot takes a real new session.
    let session = try await router.makeMCPSession(requester: "New client")
    let response = await initialize(session.transport)
    #expect(response.statusCode == 200)
    await router.finishMCPSessionResponse(session, response: response, initializing: true, method: "POST")
    #expect(await router.mcpSessions.count == APIRouter.mcpSessionLimit)
    await router.stopMCP()
}

@Test func mcpCapRefusesWhenEverySessionIsBusyAndFreesNothing() async throws {
    let harness = try await MCPHarness(rows: [])
    let router = harness.router
    let now = Date()
    // Recently used, a request in flight, or a running job of its own: none may be freed.
    for index in 0..<11 {
        let session = try await router.installSessionForCapTest("open-\(index)", idleFor: 1200, now: now, requester: "Codex")
        await router.markSessionBusyForCapTest(session.key)
        if index < 4 { await router.markSessionStreamingForCapTest(session.key) }
    }
    try await router.fillSessionsForCapTest(leaving: 1, idleFor: 120, now: now)
    let owner = try await router.installSessionForCapTest("job-owner", idleFor: 2400, now: now)
    let entry = CatalogEntry(row: ModelRow(id: "slow", name: "Slow", kind: "voices", precisions: ["int4"], selectedPrecision: "int4"), sizesByDtype: ["int4": 1])
    let job = try await MCPSessionContext.$key.withValue(owner.key) {
        try await router.startMCPJob(kind: .load, entry: entry, operation: nil, dtype: "int4", requester: "Cap test") { _ in
            try await Task.sleep(for: .seconds(600)); return CallTool.Result(content: [])
        }
    }
    #expect(await job.status == .running)

    do {
        try await router.admitMCPSession(now: now)
        Issue.record("Expected the cap to refuse")
    } catch let failure as HTTPFailure {
        #expect(failure.status == 429)
        #expect(failure.message.contains("all are in use") && failure.message.contains("nothing was closed"))
        // The refusal names who holds the sessions, largest group first.
        #expect(
            failure.message.contains(
                "all are in use: Cap test ×\(APIRouter.mcpSessionLimit - 11) (1 busy, last used 2 min–40 min ago), Codex ×11 (11 busy, last used 20 min ago);"),
            "\(failure.message)")
    }
    #expect(await router.mcpSessions.count == APIRouter.mcpSessionLimit)
    #expect(await job.status == .running)

    // Once the job ends, its owner is the idle one and is freed.
    await job.cancel()
    try await router.admitMCPSession(now: now)
    #expect(await router.mcpSessions["job-owner"] == nil)
    await harness.close()
}

@Test func mcpFreedClientIsToldItsSessionExpiredAndReconnects() async throws {
    let router = APIRouter(service: StubModelsService(), support: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-" + UUID().uuidString))
    let now = Date()
    try await router.fillSessionsForCapTest(leaving: 1, idleFor: 10, now: now)
    try await router.installSessionForCapTest("quit-agent", idleFor: 600, now: now)
    try await router.admitMCPSession(now: now)

    do {
        _ = try await router.touchMCPSession("quit-agent")
        Issue.record("Expected the freed session to be gone")
    } catch let failure as HTTPFailure {
        #expect(failure.status == 404 && failure.message.contains("initialize a new session"))
    }
    // The client initializes again and gets a working session.
    try await router.admitMCPSession(now: Date())
    let session = try await router.makeMCPSession(requester: "quit-agent again")
    let response = await initialize(session.transport)
    #expect(response.statusCode == 200)
    await router.finishMCPSessionResponse(session, response: response, initializing: true, method: "POST")
    let id = try #require(response.headers.first { $0.key.lowercased() == "mcp-session-id" }?.value)
    #expect(try await router.touchMCPSession(id).key == session.key)
    #expect(await router.mcpSessions.count == APIRouter.mcpSessionLimit)
    await router.stopMCP()
}

@Test func mcpCapCountsInitializationsStillInProgress() async throws {
    let router = APIRouter(service: StubModelsService(), support: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-" + UUID().uuidString))
    let now = Date()
    try await router.fillSessionsForCapTest(leaving: 1, idleFor: 10, now: now)
    try await router.admitMCPSession(now: now)
    await router.setPendingSessionsForCapTest(1)
    await #expect(throws: HTTPFailure.self) { try await router.admitMCPSession(now: now) }
    #expect(await router.mcpSessions.count == APIRouter.mcpSessionLimit - 1)
    await router.stopMCP()
}

/// The case seen live: 32 sessions held while only three clients were still connected. Agents that quit
/// with their standalone GET stream open must not keep counting as busy; one still connected must.
@Test(.timeLimit(.minutes(1))) func mcpCapFreesAQuitAgentsSessionButNotAConnectedOne() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-live-" + UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let server = ArsenalAPIServer(service: StubModelsService(), supportDirectory: root, port: 0)
    let port = try await server.start()
    defer { server.stop() }
    let token = try String(contentsOf: root.appendingPathComponent("mcp-token"), encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
    let endpoint = URL(string: "http://127.0.0.1:\(port)/mcp")!
    func request(_ method: String, session: String? = nil, body: String? = nil) -> URLRequest {
        var request = URLRequest(url: endpoint)
        request.httpMethod = method
        request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
        request.setValue(method == "GET" ? "text/event-stream" : "application/json, text/event-stream", forHTTPHeaderField: "Accept")
        if let body { request.httpBody = Data(body.utf8); request.setValue("application/json", forHTTPHeaderField: "Content-Type") }
        if let session { request.setValue(session, forHTTPHeaderField: "MCP-Session-Id") }
        return request
    }
    /// One agent: initialize, then open its standalone GET stream on its own URLSession (its own TCP connection).
    func connect(_ name: String) async throws -> (id: String, client: URLSession, stream: Task<Void, Never>) {
        let client = URLSession(configuration: .ephemeral)
        let initialize =
            #"{"jsonrpc":"2.0","id":1,"method":"initialize","params":"#
            + #"{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"\#(name)","version":"1"}}}"#
        let (_, response) = try await client.data(for: request("POST", body: initialize))
        let id = try #require((response as? HTTPURLResponse)?.value(forHTTPHeaderField: "MCP-Session-Id"))
        _ = try await client.data(for: request("POST", session: id, body: #"{"jsonrpc":"2.0","method":"notifications/initialized"}"#))
        let stream = Task {
            guard let (bytes, _) = try? await client.bytes(for: request("GET", session: id)) else { return }
            do { for try await _ in bytes {} } catch {}
        }
        return (id, client, stream)
    }
    let quit = try await connect("quit-agent"), live = try await connect("live-agent")
    let router = server.router
    func streaming(_ id: String) async -> Bool {
        guard let key = await router.mcpSessions[id]?.key else { return false }
        return await router.mcpSessionStreams[key] != nil
    }
    for _ in 0..<200 {
        if await streaming(quit.id), await streaming(live.id) { break }
        try await Task.sleep(for: .milliseconds(20))
    }
    #expect(await streaming(quit.id))
    #expect(await streaming(live.id))

    // The quitting agent's process ends: its connection closes without a DELETE.
    quit.stream.cancel(); quit.client.invalidateAndCancel()
    for _ in 0..<750 {
        if await !streaming(quit.id) { break }
        try await Task.sleep(for: .milliseconds(20))
    }
    #expect(await !streaming(quit.id))
    #expect(await streaming(live.id))

    // Ten minutes later the cap is full; the quit agent's session goes before the one still listening.
    let later = Date().addingTimeInterval(600)
    try await router.fillSessionsForCapTest(leaving: 0, idleFor: 10, now: later)
    try await router.admitMCPSession(now: later)
    #expect(await router.mcpSessions[quit.id] == nil)
    #expect(await router.mcpSessions[live.id] != nil)

    // Still full: the live agent only listens, idle ten minutes, so it is freed next; its stream ends and its next
    // request is told the session expired.
    try await router.installSessionForCapTest("newcomer", idleFor: 0, now: later)
    try await router.admitMCPSession(now: later)
    #expect(await router.mcpSessions[live.id] == nil)
    for _ in 0..<250 where await router.mcpSessionStreams.isEmpty == false { try await Task.sleep(for: .milliseconds(20)) }
    #expect(await router.mcpSessionStreams.isEmpty)
    _ = await live.stream.value
    let (_, again) = try await live.client.data(for: request("POST", session: live.id, body: #"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#))
    #expect((again as? HTTPURLResponse)?.statusCode == 404)
    live.client.invalidateAndCancel()
}

/// The hourly expiry frees only sessions with nothing open: a client that has only listened on its stream for over an
/// hour is still connected and keeps its session.
@Test func mcpHourlyPurgeKeepsASessionWithAnOpenStream() async throws {
    let router = APIRouter(service: StubModelsService(), support: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-" + UUID().uuidString))
    let now = Date()
    let listening = try await router.installSessionForCapTest("listening", idleFor: 7200, now: now)
    await router.markSessionStreamingForCapTest(listening.key)
    try await router.installSessionForCapTest("abandoned", idleFor: 7200, now: now)
    await router.purgeMCPSessions(now: now)
    #expect(await router.mcpSessions["listening"] != nil)
    #expect(await router.mcpSessions["abandoned"] == nil)
    await router.stopMCP()
}

/// At the cap, a session whose client only listens on its standing stream and has been idle five minutes is freed;
/// one with a request in flight or a running job never is, even when it also streams.
@Test func mcpCapFreesAStreamOnlySessionButNeverABusyOne() async throws {
    let router = APIRouter(service: StubModelsService(), support: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-" + UUID().uuidString))
    let now = Date()
    let requesting = try await router.installSessionForCapTest("streaming-and-requesting", idleFor: 7200, now: now)
    await router.markSessionStreamingForCapTest(requesting.key); await router.markSessionBusyForCapTest(requesting.key)
    let listening = try await router.installSessionForCapTest("only-listening", idleFor: 600, now: now)
    await router.markSessionStreamingForCapTest(listening.key)
    let fresh = try await router.installSessionForCapTest("listening-recently", idleFor: 60, now: now)
    await router.markSessionStreamingForCapTest(fresh.key)
    try await router.fillSessionsForCapTest(leaving: 0, idleFor: 30, now: now)

    try await router.admitMCPSession(now: now)
    #expect(await router.mcpSessions["only-listening"] == nil)
    #expect(await router.mcpSessions["streaming-and-requesting"] != nil)
    #expect(await router.mcpSessions["listening-recently"] != nil)
    #expect(await router.mcpSessionStreams[listening.key] == nil)

    // Refill: the remaining streamers are busy or recent, so nothing more is freed.
    try await router.installSessionForCapTest("refill", idleFor: 30, now: now)
    await #expect(throws: HTTPFailure.self) { try await router.admitMCPSession(now: now) }
    #expect(await router.mcpSessions["streaming-and-requesting"] != nil)
    await router.stopMCP()
}

@Test func mcpSessionLimitLeavesRoomForManyAgents() {
    #expect(APIRouter.mcpSessionLimit == 256)
    #expect(ArsenalAPIServer.connectionLimit == 512)
    // The process may hold every connection's socket on both ends of a test, plus model files and worker pipes.
    #expect(ArsenalAPIServer.raiseOpenFileLimit() >= min(ArsenalAPIServer.openFileLimit, rlim_t(ArsenalAPIServer.connectionLimit * 2)))
}

/// Status surfaces list sessions per client so the next refusal can be diagnosed without reconnecting.
@Test func mcpStatusListsSessionsPerClient() async throws {
    let router = APIRouter(service: StubModelsService(), support: FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-mcp-cap-" + UUID().uuidString))
    let now = Date()
    for index in 0..<3 {
        let session = try await router.installSessionForCapTest("claude-\(index)", idleFor: Double(60 * (index + 1)), now: now, requester: "Claude Code")
        await router.markSessionStreamingForCapTest(session.key)
        if index == 0 { await router.markSessionBusyForCapTest(session.key) }
    }
    try await router.installSessionForCapTest("codex", idleFor: 30, now: now, requester: "Codex")
    #expect(await router.mcpSessionsLine(now: now) == "MCP sessions: 4 of 256: Claude Code ×3 (1 busy, 3 listening) · Codex ×1 (0 busy, 0 listening).")
    let object = await router.mcpSessionsObject(now: now)
    #expect(object["open"] == 4 && object["limit"] == 256)
    let first = try #require(object["clients"]?.array?.first)
    #expect(first["client"] == "Claude Code" && first["sessions"] == 3 && first["busy"] == 1 && first["idle"] == 2 && first["streaming"] == 3)
    #expect(first["last_used_s"] == 60 && first["oldest_used_s"] == 180)
    await router.stopMCP()
}

/// A long client list is cut to the ten biggest, then a count, so one refusal or status line stays short.
@Test func mcpClientListShowsTenThenACount() {
    let parts = (1...12).map { "c\($0)" }
    #expect(APIRouter.firstTen(parts, separator: ", ") == (1...10).map { "c\($0)" }.joined(separator: ", ") + ", and 2 more")
    #expect(APIRouter.firstTen(["a", "b"], separator: ", ") == "a, b")
}
