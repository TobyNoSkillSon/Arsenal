// SPDX-License-Identifier: MIT
// Arsenal shims for the upstream port's profiling hooks (xocialize/mlx-profiling is not linked here): every call is a
// no-op, so the ported files keep their structure and a diff against upstream stays small.
import Darwin
import Foundation

final class MLXProfiler: @unchecked Sendable {
    static let shared = MLXProfiler()
    struct Span {}
    func beginRun(_ label: String) {}
    func endRun() {}
    func begin(_ phase: String, _ label: String, note: String? = nil) -> Span { Span() }
    func end(_ span: Span) {}
    func note(_ text: String) {}
}

/// Process physical footprint in bytes (task_vm_info.phys_footprint), as the upstream harness reports it.
func physFootprintBytes() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return result == KERN_SUCCESS ? info.phys_footprint : 0
}
