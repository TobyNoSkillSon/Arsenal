// SPDX-License-Identifier: MIT
import IntegrationKit

/// Owned by the video integrator. Register adapters here; no changes to the HTTP API, pins or native dispatcher.
/// No conversion is registered: LTX-2.5 Fast serves its vendor int8 pack exactly as pinned.
public enum VideoWorker {
    public static var registrations: [NativeRegistration] {
        [NativeRegistration(["ltx2.5"]) { LTXAdapter() }]
    }
    public static func run() {
        NativeFamilyWorker.run(family: "video", kinds: ["video"], operations: ["generate_video", "image_to_video"], registrations: registrations)
    }
}
