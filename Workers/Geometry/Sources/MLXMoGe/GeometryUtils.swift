// swiftlint:disable all
// Vendored inference source; see PORTED-FROM.md.
// Geometry utilities for MoGe-2 post-processing.
//
// Pure-MLX helpers (UV grids, intrinsics, unprojection) live here. The
// focal/shift recovery that Python implements with `scipy.optimize.least_squares`
// is ported to Swift in MoGeInference.swift as a small Levenberg-Marquardt solver.

import MLX
import Foundation

/// Generate normalized UV coordinates for a view plane, matching
/// MoGe's `normalized_view_plane_uv`.
///
/// - Parameters:
///   - width: Grid width
///   - height: Grid height
///   - aspectRatio: Image width / height
///   - dtype: Output dtype
/// - Returns: `(height, width, 2)` tensor with UV at pixel centres:
///   `u` spans `±spanX * (width - 1) / width`, `v` spans `±spanY * (height - 1) / height`
///   (`moge/utils/geometry_torch.py`), so the plane edges, not the outer samples, sit at ±span.
public func normalizedViewPlaneUV(
    width: Int,
    height: Int,
    aspectRatio: Float,
    dtype: DType = .float32
) -> MLXArray {
    let u = MLXArray(viewPlaneAxis(count: width, span: viewPlaneSpans(aspectRatio).x)).asType(dtype) // (W,)
    let v = MLXArray(viewPlaneAxis(count: height, span: viewPlaneSpans(aspectRatio).y)).asType(dtype) // (H,)

    // meshgrid(v, u, indexing="ij") -> (gridV, gridU) both (H, W)
    let gridU = broadcast(u.expandedDimensions(axis: 0), to: [height, width]) // (H, W)
    let gridV = broadcast(v.expandedDimensions(axis: 1), to: [height, width]) // (H, W)

    return stacked([gridU, gridV], axis: -1) // (H, W, 2)
}

/// Half extents of the normalized view plane: `aspect / diag`, `1 / diag`.
public func viewPlaneSpans(_ aspectRatio: Float) -> (x: Float, y: Float) {
    let diagonal = (1.0 + aspectRatio * aspectRatio).squareRoot()
    return (aspectRatio / diagonal, 1.0 / diagonal)
}

/// Pixel-centre coordinates along one view-plane axis:
/// `torch.linspace(-span * (n - 1) / n, span * (n - 1) / n, n)`.
public func viewPlaneAxis(count: Int, span: Float) -> [Float] {
    guard count > 1 else { return [Float](repeating: 0, count: max(count, 0)) }
    let end = span * Float(count - 1) / Float(count)
    let step = (2 * end) / Float(count - 1)
    // torch.linspace fills the first half from the start and the second half from the end.
    return (0..<count).map { i in i < count / 2 ? -end + step * Float(i) : end - step * Float(count - 1 - i) }
}

/// Source indices of `F.interpolate(mode="nearest")` along one axis:
/// `min(floor(i * (inSize / outSize)), inSize - 1)` in float32, as ATen's `nearest_idx`.
public func nearestSourceIndices(inSize: Int, outSize: Int) -> [Int] {
    if inSize == outSize { return Array(0..<outSize) }
    if outSize == 2 * inSize { return (0..<outSize).map { $0 >> 1 } }
    let scale = Float(inSize) / Float(outSize)
    return (0..<outSize).map { min(Int(floorf(Float($0) * scale)), inSize - 1) }
}

/// Build a `(B, 3, 3)` intrinsics matrix from per-sample focal/principal arrays.
public func intrinsicsFromFocalCenter(
    fx: [Float],
    fy: [Float],
    cx: [Float],
    cy: [Float]
) -> MLXArray {
    let B = fx.count
    precondition(fy.count == B && cx.count == B && cy.count == B)
    var rows: [[Float]] = []
    for i in 0..<B {
        rows.append([
            fx[i], 0, cx[i],
            0, fy[i], cy[i],
            0, 0, 1
        ])
    }
    let flat = rows.flatMap { $0 }
    return MLXArray(flat).reshaped([B, 3, 3])
}

/// Unproject a depth map to a 3D point cloud using camera intrinsics.
///
/// - Parameters:
///   - depth: `(B, H, W)` depth values
///   - intrinsics: `(B, 3, 3)` normalized intrinsics (cx/cy in [0,1])
///   - height: Image height
///   - width: Image width
/// - Returns: `(B, H, W, 3)` point cloud
public func depthMapToPointMap(
    depth: MLXArray,
    intrinsics: MLXArray,
    height: Int,
    width: Int
) -> MLXArray {
    let isBatched = depth.ndim == 3
    let depthBatched = isBatched ? depth : depth.expandedDimensions(axis: 0)
    let intrinsicsBatched = intrinsics.ndim == 3 ? intrinsics : intrinsics.expandedDimensions(axis: 0)

    let B = depthBatched.dim(0)
    let H = height
    let W = width

    // Pixel coordinates in [0, 1] with half-pixel offsets.
    let u = MLX.linspace(0.5 / Float(W), 1 - 0.5 / Float(W), count: W) // (W,)
    let v = MLX.linspace(0.5 / Float(H), 1 - 0.5 / Float(H), count: H) // (H,)

    let gridU = broadcast(u.expandedDimensions(axis: 0), to: [H, W]) // (H, W)
    let gridV = broadcast(v.expandedDimensions(axis: 1), to: [H, W]) // (H, W)

    let gridU4 = gridU.reshaped([1, H, W, 1])
    let gridV4 = gridV.reshaped([1, H, W, 1])

    let fx = intrinsicsBatched[0..., 0, 0].reshaped([B, 1, 1, 1])
    let fy = intrinsicsBatched[0..., 1, 1].reshaped([B, 1, 1, 1])
    let cx = intrinsicsBatched[0..., 0, 2].reshaped([B, 1, 1, 1])
    let cy = intrinsicsBatched[0..., 1, 2].reshaped([B, 1, 1, 1])

    let depth4 = depthBatched.expandedDimensions(axis: -1) // (B, H, W, 1)

    let x = (gridU4 - cx) / fx * depth4
    let y = (gridV4 - cy) / fy * depth4
    let z = depth4

    var result = concatenated([x, y, z], axis: -1) // (B, H, W, 3)
    if !isBatched {
        result = result[0]
    }
    return result
}

// swiftlint:enable all
