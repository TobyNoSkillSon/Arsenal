// SPDX-License-Identifier: MIT
// Arsenal-side stand-in for the Vella-app piece the vendored model code names. Vella's child-process self-test
// (FastPathGate) is not part of Arsenal; see PROVENANCE.md.
import Foundation

/// Vella's gate writes kernel diagnostics to a lab log; Arsenal has no such log, so the hook is silent.
enum FastPathGate {
    static func debug(_ line: String) {}
}
