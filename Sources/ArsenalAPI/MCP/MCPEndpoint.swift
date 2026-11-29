// SPDX-License-Identifier: MIT
import Foundation
import ArsenalCore
import MCP

struct MCPSession: Sendable {
    let server: MCP.Server
    let transport: StatefulHTTPServerTransport
    let requester: String
    var touched: Date
    /// Arsenal's own handle for the session, known before the transport assigns its MCP-Session-Id.
    var key = UUID()
}
/// The session whose tool call is running, so a job it starts is recorded as its own.
enum MCPSessionContext { @TaskLocal static var key: UUID? }
extension APIRouter {
    func mcp(_ request: HTTPRequest, _ connection: HTTPConnection) async throws {
        try authorizeMCP(request)
        var session: MCPSession
        // An admitted initialization counts toward the limit until its session is stored or refused.
        var pending = false
        defer { if pending { mcpPendingSessions -= 1 } }
        if let id = request.headers["mcp-session-id"] {
            session = try touchMCPSession(id)
        } else {
            guard request.method == "POST", let body = try? WireJSON.decode(request.body), body["method"]?.string == "initialize" else {
                throw HTTPFailure(400, "Initialize MCP first, then send MCP-Session-Id.")
            }
            try await admitMCPSession()
            mcpPendingSessions += 1; pending = true
            let name = body["params"]?["clientInfo"]?["name"]?.string ?? "MCP"
            session = try await makeMCPSession(requester: ActivityRequestContext.displayName(String(name.prefix(128))))
        }
        let key = session.key
        // A GET is the session's standing stream: it keeps the client listening but is not work in progress, so it
        // does not shield the session from being freed at the cap.
        let standing = request.method == "GET"
        if standing { mcpSessionStreams[key, default: 0] += 1 } else { mcpSessionActivity[key, default: 0] += 1 }
        defer { endMCPActivity(key, stream: standing) }
        let (response, lease) = await session.transport.handleArsenalRequest(
            MCP.HTTPRequest(method: request.method, headers: request.headers, body: request.body, path: request.path))
        await finishMCPSessionResponse(session, response: response, initializing: request.headers["mcp-session-id"] == nil, method: request.method)
        if pending { mcpPendingSessions -= 1; pending = false }
        var headers = response.headers
        let type = headers.first(where: { $0.key.lowercased() == "content-type" })?.value ?? "application/json"
        headers = headers.filter { !["content-type", "connection", "transfer-encoding", "cache-control"].contains($0.key.lowercased()) }
        switch response {
        case .stream(let stream, _):
            do {
                try await connection.beginStream(headers: headers)
                for try await data in stream { try await connection.chunk(data) }
                try await connection.finishStream()
            } catch { if let lease { await session.transport.closeStandalone(ifLease: lease) }; throw error }
            if let lease { await session.transport.closeStandalone(ifLease: lease) }
        default: try await connection.respondBytes(response.bodyData ?? Data(), type: type, status: response.statusCode, headers: headers)
        }
    }
    func finishMCPSessionResponse(_ session: MCPSession, response: MCP.HTTPResponse, initializing: Bool, method: String) async {
        if let id = response.headers.first(where: { $0.key.lowercased() == "mcp-session-id" })?.value {
            if method == "DELETE" { mcpSessions.removeValue(forKey: id); await session.server.stop() } else if response.statusCode == 200 { mcpSessions[id] = session }
        }
        if initializing && response.statusCode != 200 { await session.server.stop() }
    }
    func touchMCPSession(_ id: String) throws -> MCPSession {
        guard var session = mcpSessions[id] else { throw HTTPFailure(404, "MCP session expired; initialize a new session.") }
        session.touched = Date(); mcpSessions[id] = session; return session
    }
    /// Sessions held at once, counting initializations in progress. A session is an MCP server and its transport, a
    /// few hundred kilobytes; the limit guards against a runaway client, not against memory.
    static let mcpSessionLimit = 256
    /// How long a session must be quiet before it may be freed to admit a new one at the limit.
    static let mcpEvictionIdle: TimeInterval = 300
    /// Ends one request or stream; the session counts as used at its end too, so a long call is not idle the moment
    /// it returns.
    func endMCPActivity(_ key: UUID, stream: Bool = false, now: Date = Date()) {
        if stream {
            let count = (mcpSessionStreams[key] ?? 1) - 1
            mcpSessionStreams[key] = count > 0 ? count : nil
        } else {
            let count = (mcpSessionActivity[key] ?? 1) - 1
            mcpSessionActivity[key] = count > 0 ? count : nil
        }
        if let id = mcpSessions.first(where: { $0.value.key == key })?.key { mcpSessions[id]?.touched = now }
    }
    /// The sessions owning a running job, after dropping owners of jobs that are gone.
    func mcpRunningJobOwners() async -> Set<UUID> {
        for job in mcpJobOwners.keys where mcpJobs[job] == nil { mcpJobOwners.removeValue(forKey: job) }
        var owners = Set<UUID>()
        for (job, owner) in mcpJobOwners {
            if let running = mcpJobs[job], await running.status == .running { owners.insert(owner) }
        }
        return owners
    }
    /// Makes room for one new session. Sessions idle an hour with nothing open go first; at the limit, one session idle
    /// for `mcpEvictionIdle` with no request in flight or running job of its own is freed: the least recently used
    /// with no stream open, else the least recently used whose client only listens on its standing stream (the
    /// stream ends; the client gets "session expired" and initializes again). When every session is busy, nothing is
    /// freed and the refusal names the clients holding them.
    func admitMCPSession(now: Date = Date()) async throws {
        await purgeMCPSessions(now: now)
        guard mcpSessions.count + mcpPendingSessions >= Self.mcpSessionLimit else { return }
        let runningOwners = await mcpRunningJobOwners()
        // Chosen after the awaits above, so it reflects every request that arrived meanwhile.
        let idleSince = now.addingTimeInterval(-Self.mcpEvictionIdle)
        let pick =
            mcpSessions
            .filter { $0.value.touched < idleSince && mcpSessionActivity[$0.value.key] == nil && !runningOwners.contains($0.value.key) }
            .min { a, b in
                // A session whose client is gone (no stream) goes before one whose client still listens.
                let (sa, sb) = (mcpSessionStreams[a.value.key] != nil, mcpSessionStreams[b.value.key] != nil)
                return sa != sb ? !sa : a.value.touched < b.value.touched
            }
        guard let pick, let evicted = mcpSessions.removeValue(forKey: pick.key) else {
            let clients = mcpSessionClients(now: now, runningOwners: runningOwners)
                .map { "\($0.client) ×\($0.sessions) (\($0.busy) busy, last used \(Self.mcpAgeRange($0.newestIdle, $0.oldestIdle)) ago)" }
            throw HTTPFailure(
                429,
                "Arsenal has \(mcpSessions.count) MCP sessions open and all are in use: \(Self.firstTen(clients, separator: ", ")); nothing was closed. "
                    + "Try again when one finishes, or DELETE a session you no longer need.")
        }
        mcpSessionStreams.removeValue(forKey: evicted.key)
        await evicted.server.stop()
    }
    /// Sessions grouped by client, largest group first: how many, how many busy (a request in flight or a running job),
    /// how many listening on a standing stream, and how long since the newest and oldest were last used.
    struct MCPClientSessions: Equatable {
        var client: String, sessions = 0, busy = 0, streaming = 0
        var newestIdle: TimeInterval = .infinity, oldestIdle: TimeInterval = 0
    }
    func mcpSessionClients(now: Date = Date(), runningOwners: Set<UUID>) -> [MCPClientSessions] {
        var groups: [String: MCPClientSessions] = [:]
        for session in mcpSessions.values {
            var group = groups[session.requester] ?? MCPClientSessions(client: session.requester)
            let idle = max(0, now.timeIntervalSince(session.touched))
            group.sessions += 1
            if mcpSessionActivity[session.key] != nil || runningOwners.contains(session.key) { group.busy += 1 }
            if mcpSessionStreams[session.key] != nil { group.streaming += 1 }
            group.newestIdle = min(group.newestIdle, idle); group.oldestIdle = max(group.oldestIdle, idle)
            groups[session.requester] = group
        }
        return groups.values.sorted { $0.sessions != $1.sessions ? $0.sessions > $1.sessions : $0.client < $1.client }
    }
    static func mcpAge(_ seconds: TimeInterval) -> String {
        seconds < 60 ? "\(Int(seconds)) s" : seconds < 3600 ? "\(Int(seconds / 60)) min" : "\(Int(seconds / 3600)) h"
    }
    static func mcpAgeRange(_ newest: TimeInterval, _ oldest: TimeInterval) -> String {
        let a = mcpAge(newest), b = mcpAge(oldest)
        return a == b ? a : "\(a)–\(b)"
    }
    /// The sessions for status surfaces: the limit, the total and one entry per client.
    func mcpSessionsObject(now: Date = Date()) async -> JSONObject {
        let clients = mcpSessionClients(now: now, runningOwners: await mcpRunningJobOwners())
        return [
            "open": .number(Double(mcpSessions.count)), "limit": .number(Double(Self.mcpSessionLimit)),
            "clients": .array(
                clients.map {
                    [
                        "client": .string($0.client), "sessions": .number(Double($0.sessions)), "busy": .number(Double($0.busy)),
                        "streaming": .number(Double($0.streaming)), "idle": .number(Double($0.sessions - $0.busy)),
                        "last_used_s": .number($0.newestIdle.rounded()), "oldest_used_s": .number($0.oldestIdle.rounded())
                    ]
                })
        ]
    }
    func mcpSessionsLine(now: Date = Date()) async -> String {
        let clients = mcpSessionClients(now: now, runningOwners: await mcpRunningJobOwners())
        let parts = clients.map { "\($0.client) ×\($0.sessions) (\($0.busy) busy, \($0.streaming) listening)" }
        return "MCP sessions: \(mcpSessions.count) of \(Self.mcpSessionLimit)" + (parts.isEmpty ? "." : ": " + Self.firstTen(parts, separator: " · ") + ".")
    }
    /// The ten clients with most sessions (the list is sorted that way), then how many more, so one message stays short.
    static func firstTen(_ parts: [String], separator: String) -> String {
        parts.prefix(10).joined(separator: separator) + (parts.count > 10 ? "\(separator)and \(parts.count - 10) more" : "")
    }
    /// Stops sessions quiet for an hour with no request or stream still open. A client still listening keeps its
    /// session below the cap.
    func purgeMCPSessions(now: Date = Date()) async {
        // Re-read each session after every await: the actor serves other requests while a server stops, and a session
        // used meanwhile must stay. Remove first, then stop, so no request is routed to a stopping server.
        for id in Array(mcpSessions.keys) {
            guard let old = mcpSessions[id], old.touched < now.addingTimeInterval(-3600), mcpSessionActivity[old.key] == nil, mcpSessionStreams[old.key] == nil
            else { continue }
            mcpSessions.removeValue(forKey: id)
            await old.server.stop()
        }
    }
    func makeMCPSession(requester: String) async throws -> MCPSession {
        let transport = StatefulHTTPServerTransport()
        let key = UUID()
        let server = MCP.Server(
            name: MCPNames.server, version: Self.releaseVersion(), instructions: MCPTools.instructions, capabilities: .init(resources: .init(), tools: .init()))
        await server.withMethodHandler(ListTools.self) { _ in .init(tools: MCPTools.all) }
        await server.withMethodHandler(CallTool.self) { [self, weak server] params in
            guard let definition = MCPTools.all.first(where: { $0.name == params.name }) else { throw MCPError.invalidParams("Unknown tool; call tools/list.") }
            let arguments: JSONObject
            do {
                arguments = try wireObject(params.arguments ?? [:])
                let schema = try JSONDecoder().decode(JSONValue.self, from: JSONEncoder().encode(definition.inputSchema))
                try OperationSchemaValidator.validate(.object(arguments), schema: schema)
            } catch {
                let message = (error as? WorkerFailure)?.message ?? error.localizedDescription
                return MCPFailure(.invalidInput, "\(params.name) arguments: \(message)").result
            }
            return try await MCPSessionContext.$key.withValue(key) {
                try await ActivityRequestContext.$requester.withValue(requester) {
                    try await LoadMemoryContext.$force.withValue(arguments["force"]?.bool == true) {
                        try await self.callMCPTool(params.name, arguments: arguments, requester: requester, server: server, progress: params._meta?.progressToken)
                    }
                }
            }
        }
        await server.withMethodHandler(ListResources.self) { [self] _ in .init(resources: await mcpResources()) }
        await server.withMethodHandler(ReadResource.self) { [self] params in .init(contents: [try await readMCPResource(params.uri)]) }
        try await server.start(transport: transport)
        return .init(server: server, transport: transport, requester: requester, touched: Date(), key: key)
    }
    func mcpConnect(_ request: HTTPRequest, _ connection: HTTPConnection) async throws {
        guard request.method == "GET" else { throw HTTPFailure(405, "Use GET.") }
        let endpoint = origin + "/mcp"
        try await connection.respond([
            "url": endpoint, "token_path": support.appendingPathComponent("mcp-token").path,
            "claude": "claude mcp add --transport http arsenal \(endpoint) --header \"Authorization: Bearer $ARSENAL_MCP_TOKEN\"",
            "codex": "codex mcp add arsenal --url \(endpoint) --bearer-token-env-var ARSENAL_MCP_TOKEN"
        ])
    }
    func playbackControl(_ request: HTTPRequest, _ connection: HTTPConnection) async throws {
        if request.method == "POST" {
            let body = try object(request)
            if let value = body["muted"] { guard let muted = value.bool else { throw HTTPFailure(422, "muted must be boolean.") }; try await playback.setMuted(muted) }
            if body["stop"]?.bool == true { await playback.stop() }
        } else if request.method != "GET" {
            throw HTTPFailure(405, "Use GET or POST.")
        }
        try await connection.respondBytes(try JSONEncoder().encode(await playback.snapshot()), type: "application/json")
    }
}

extension APIRouter {
    func stopMCP() async {
        for task in operationJobTasks.values { task.cancel() }
        operationJobTasks.removeAll()
        let sessions = mcpSessions.values; mcpSessions.removeAll(); mcpSessionActivity.removeAll(); mcpSessionStreams.removeAll(); mcpJobOwners.removeAll()
        for session in sessions { await session.server.stop() }
        let jobs = mcpJobs.values; mcpJobs.removeAll()
        for job in jobs {
            await job.interrupt()
            if let record = mcpJobRecords[job.id], record.status == .running { mcpJobRecords[job.id] = await job.record() }
        }
        for get in mcpGets.values { get.task.cancel() }
        mcpGets.removeAll()
        saveMCPJobRecords()
    }
}
