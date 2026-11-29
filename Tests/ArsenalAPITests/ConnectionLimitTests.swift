// SPDX-License-Identifier: MIT
import Foundation
import Testing
import ArsenalCore
@testable import ArsenalAPI

/// A plain blocking TCP client, so the test controls exactly when each connection opens and what it sends.
private func openSocket(_ port: Int) throws -> Int32 {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else { throw POSIXError(.EBADF) }
    var timeout = timeval(tv_sec: 5, tv_usec: 0)
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
    var address = sockaddr_in()
    address.sin_family = sa_family_t(AF_INET)
    address.sin_port = in_port_t(UInt16(port).bigEndian)
    address.sin_addr.s_addr = inet_addr("127.0.0.1")
    let result = withUnsafePointer(to: &address) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
    guard result == 0 else { close(fd); throw POSIXError(.ECONNREFUSED) }
    return fd
}

private func readAll(_ fd: Int32) -> String {
    var data = Data()
    var buffer = [UInt8](repeating: 0, count: 4096)
    while true {
        let count = read(fd, &buffer, buffer.count)
        guard count > 0 else { break }
        data.append(buffer, count: count)
    }
    return String(decoding: data, as: UTF8.self)
}

/// Past the connection limit a client gets a clear 503 answer, not a silent reset.
@Test(.timeLimit(.minutes(1))) func connectionPastTheLimitIsAnsweredWith503() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("arsenal-connection-limit-" + UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let server = ArsenalAPIServer(service: StubModelsService(), supportDirectory: root, port: 0)
    let port = try await server.start()
    defer { server.stop() }
    // Idle connections that have sent nothing yet hold every slot (each waits up to 10 s for its request head).
    var held: [Int32] = []
    defer { held.forEach { close($0) } }
    // Opened in batches the listener accepts before the next, so the kernel's accept backlog (128) never overflows.
    while held.count < ArsenalAPIServer.connectionLimit {
        for _ in 0..<min(64, ArsenalAPIServer.connectionLimit - held.count) { held.append(try openSocket(port)) }
        for _ in 0..<250 where server.openConnections < held.count { try await Task.sleep(for: .milliseconds(10)) }
    }
    #expect(server.openConnections == ArsenalAPIServer.connectionLimit)

    let extra = try openSocket(port)
    defer { close(extra) }
    let head = "GET /arsenal/v1/status HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n\r\n"
    _ = head.withCString { write(extra, $0, strlen($0)) }
    let answer = await Task.detached { readAll(extra) }.value
    #expect(answer.hasPrefix("HTTP/1.1 503 Service Unavailable\r\n"), "got: \(answer.prefix(120))")
    #expect(answer.contains("connections"))
    #expect(server.openConnections == ArsenalAPIServer.connectionLimit)
}

/// Live MCP streams hold one connection each for their whole life; a full set of sessions must leave room for requests.
@Test func connectionLimitLeavesRoomBeyondEveryMCPSession() {
    #expect(ArsenalAPIServer.connectionLimit > APIRouter.mcpSessionLimit)
}
