// SPDX-License-Identifier: Apache-2.0
// Pose encodings to cameras: solv3r/network/cameras.py `pose_enc_to_extri_intri`, `quat_to_mat` (PyTorch3D, BSD-3,
// scalar-last as in DVLT) and `to4x4`.
import Foundation

public struct Solv3RCamera: Equatable, Sendable {
    /// Camera-to-world, row-major 4x4, in the frame of view 0 (OpenCV axes: x right, y down, z forward).
    public var c2w: [[Double]]
    /// Intrinsics in pixels at the model resolution, row-major 3x3; principal point at the image centre.
    public var k: [[Double]]

    /// Pose encoding `[tx, ty, tz, qx, qy, qz, qw, fov_h, fov_w]` at model size `height x width`.
    public init(poseEncoding p: [Double], height: Int, width: Int) {
        precondition(p.count == 9)
        let n = max((p[3] * p[3] + p[4] * p[4] + p[5] * p[5] + p[6] * p[6]).squareRoot(), 1e-12) // F.normalize eps
        let i = p[3] / n, j = p[4] / n, kq = p[5] / n, r = p[6] / n
        let twoS = 2 / (i * i + j * j + kq * kq + r * r)
        let rot = [
            [1 - twoS * (j * j + kq * kq), twoS * (i * j - kq * r), twoS * (i * kq + j * r)],
            [twoS * (i * j + kq * r), 1 - twoS * (i * i + kq * kq), twoS * (j * kq - i * r)],
            [twoS * (i * kq - j * r), twoS * (j * kq + i * r), 1 - twoS * (i * i + j * j)]
        ]
        c2w = (0..<3).map { row in rot[row] + [p[row]] } + [[0, 0, 0, 1]]
        let eps = 1e-3
        let fovH = min(max(p[7], eps), Double.pi - eps), fovW = min(max(p[8], eps), Double.pi - eps)
        let fy = 0.5 * Double(height) / tan(0.5 * fovH), fx = 0.5 * Double(width) / tan(0.5 * fovW)
        k = [[fx, 0, 0.5 * Double(width)], [0, fy, 0.5 * Double(height)], [0, 0, 1]]
    }
}
