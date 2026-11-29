// SPDX-License-Identifier: MIT
import Foundation
import Network
import ArsenalCore

/// The app and test executable host the same listener and router. No separate inference service is started here.
public final class ArsenalAPIServer: @unchecked Sendable {
    public static let preferredPort: UInt16 = 8798
    let router: APIRouter
    private let support: URL
    private let requestedPort: UInt16
    private let queue = DispatchQueue(label: "arsenal.http.listener")
    private let lock = NSLock()
    private var listener: NWListener?
    private var connections: [UUID: HTTPConnection] = [:]
    public private(set) var port = 0
    /// Connections served at once. Each live MCP client holds one for its stream, so the limit sits above the MCP session
    /// limit and a full set of sessions still leaves room for their requests.
    static let connectionLimit = APIRouter.mcpSessionLimit * 2
    /// Open files the process may hold. Apps start with a soft limit of 256, below `connectionLimit` sockets plus the
    /// model files and worker pipes; `start` raises it to this (or to the hard limit, when lower).
    static let openFileLimit: rlim_t = 4096
    /// Connections past the limit are told so with a 503; past this many such answers in flight, they are dropped.
    static let refusalLimit = 32
    private var refusing = 0
    var openConnections: Int { lock.withLock { connections.count } }
    public init(service: any ModelsService, supportDirectory: URL? = nil, port: UInt16? = nil) {
        support =
            supportDirectory
            ?? URL(fileURLWithPath: ProcessInfo.processInfo.environment["ARSENAL_SUPPORT_DIR"] ?? NSHomeDirectory() + "/Library/Application Support/Arsenal", isDirectory: true)
        requestedPort = port ?? ProcessInfo.processInfo.environment["ARSENAL_API_PORT"].flatMap(UInt16.init) ?? Self.preferredPort
        router = APIRouter(service: service, support: support)
    }
    @discardableResult public func start() async throws -> Int {
        Self.raiseOpenFileLimit()
        try await router.prepareMCP()
        do { port = try await listen(requestedPort) } catch { guard requestedPort != 0 else { throw error }; port = try await listen(0) }
        await router.setPort(port)
        try FileManager.default.createDirectory(at: support, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try jsonData(["api": 1, "port": port, "pid": ProcessInfo.processInfo.processIdentifier]).write(to: support.appendingPathComponent("status.json"), options: .atomic)
        return port
    }
    /// Raises the soft open-file limit to `openFileLimit` when it is lower; never lowers it. Returns the soft limit after.
    @discardableResult static func raiseOpenFileLimit(to wanted: rlim_t = openFileLimit) -> rlim_t {
        var limit = rlimit()
        guard getrlimit(RLIMIT_NOFILE, &limit) == 0 else { return 0 }
        let target = min(wanted, limit.rlim_max)
        guard limit.rlim_cur < target else { return limit.rlim_cur }
        let before = limit.rlim_cur
        limit.rlim_cur = target
        return setrlimit(RLIMIT_NOFILE, &limit) == 0 ? target : before
    }
    private func listen(_ requested: UInt16) async throws -> Int {
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: NWEndpoint.Port(rawValue: requested) ?? .any)
        let candidate = try NWListener(using: parameters)
        lock.withLock { listener = candidate }
        candidate.newConnectionHandler = { [weak self] connection in self?.accept(connection) }
        return try await withCheckedThrowingContinuation { continuation in
            let settled = StartGate()
            candidate.stateUpdateHandler = { state in
                switch state {
                case .ready: if settled.once() { continuation.resume(returning: Int(candidate.port?.rawValue ?? 0)) }
                case .failed(let error): candidate.cancel(); if settled.once() { continuation.resume(throwing: error) }
                case .cancelled: if settled.once() { continuation.resume(throwing: CancellationError()) }
                default: break
                }
            }
            candidate.start(queue: queue)
        }
    }
    private final class StartGate: @unchecked Sendable {
        private let lock = NSLock(); private var used = false
        func once() -> Bool {
            lock.withLock {
                if used { return false }; used = true; return true
            }
        }
    }
    private func accept(_ connection: NWConnection) {
        let id = UUID()
        let session = HTTPConnection(connection) { [weak self] in _ = self?.lock.withLock { self?.connections.removeValue(forKey: id) } }
        let admitted = lock.withLock { () -> Bool in
            guard connections.count < Self.connectionLimit else { return false }; connections[id] = session; return true
        }
        guard admitted else { refuse(connection); return }
        session.begin(port: port) { [router] request, session in try await router.handle(request, session) }
    }
    /// Reads the request head, then answers 503 instead of resetting the connection.
    private func refuse(_ connection: NWConnection) {
        let answering = lock.withLock { () -> Bool in
            guard refusing < Self.refusalLimit else { return false }; refusing += 1; return true
        }
        guard answering else { connection.cancel(); return }
        let busy = HTTPConnection(connection) { [weak self] in self?.lock.withLock { self?.refusing -= 1 } }
        busy.begin(port: port) { _, _ in
            throw HTTPFailure(503, "Arsenal is serving \(Self.connectionLimit) connections at once; try again in a moment.")
        }
    }
    public func stop() {
        let active = lock.withLock { () -> [HTTPConnection] in
            listener?.cancel(); listener = nil; return Array(connections.values)
        }
        active.forEach { $0.close() }
        Task { await router.stopMCP() }
        let path = support.appendingPathComponent("status.json")
        if let data = try? Data(contentsOf: path), let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            object["pid"] as? Int == Int(ProcessInfo.processInfo.processIdentifier)
        {
            try? jsonData(["api": 1, "port": NSNull(), "pid": ProcessInfo.processInfo.processIdentifier]).write(to: path, options: .atomic)
        }
    }
}
