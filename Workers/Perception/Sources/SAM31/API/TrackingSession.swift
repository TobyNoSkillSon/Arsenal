// Vendored model implementation; source and adaptations: Workers/Perception/licenses/SAM31/PORTED-FROM.md
import Foundation
import MLX

/// A session's tracker state.
///
/// `@unchecked Sendable`: `pendingRemovals` is guarded by `lock`; every other property is read and
/// written only on the owning ``SAM31Model`` actor (the `session*` methods), which serializes all
/// MLX work.
final class SessionState: @unchecked Sendable {
    private let lock = NSLock()
    private var pendingRemovals: [Int] = []

    /// nil until the first object is added, and again after every object is removed.
    var tracker: MultiplexTrackerState?

    func requestRemoval(_ id: Int) {
        lock.withLock { pendingRemovals.append(id) }
    }

    func takePendingRemovals() -> [Int] {
        lock.withLock {
            defer { pendingRemovals = [] }
            return pendingRemovals
        }
    }
}

// MARK: - Session operations (run on the model actor)

extension SAM31Model {
    /// Adds object `id` (the "Add/refine mechanics" of the design spec).
    func sessionAddObject(
        _ s: SessionState, id: Int, frameIndex: Int, features: FrameFeatures, prompt: TrackPrompt
    ) throws {
        applyPendingRemovals(s)
        guard frameIndex >= 0 else { throw SAM31Error.invalidPrompt("frame index \(frameIndex) is negative") }
        // Validate everything before touching the state.
        var segmentPrompt: SegmentPrompt?
        var points: PointInputs?
        var maskInput: MLXArray?
        switch prompt {
        case .segment(let p):
            segmentPrompt = p
            points = try p.pointInputs()
        case .mask(let m):
            maskInput = modelResolutionBinaryMask(m)
        }

        let ff = trackerFeatures(features, interactive: true, propagation: true)
        guard let st = s.tracker else {
            // First object: this frame becomes a conditioning frame.
            let st = tracker.initState(numObjects: 1, objectIDs: [id])
            let out: FrameOutput
            if let points {
                out = tracker.trackStep(
                    st, frameIndex: frameIndex, isInitCondFrame: true, features: ff, pointInputs: points,
                    maskInputs: nil, numFrames: numFrames(frameIndex))
            } else {
                out = tracker.addMaskPrompt(
                    st, frameIndex: frameIndex, features: ff, masks: maskInput!, objectIDs: [id])
            }
            evalOutput(out)
            s.tracker = st
            return
        }

        let mux = st.multiplexState
        guard mux.availableSlots >= 1 else {
            throw SAM31Error.invalidPrompt(
                "a tracking session holds at most \(configuration.maxObjectsPerBucket) objects, and removed "
                    + "objects keep their slot until the session is empty; start another session")
        }
        // The frame's output must cover every current object; otherwise track the frame first.
        let prevOutput: FrameOutput
        if let current = currentOutput(st, frameIndex: frameIndex) {
            prevOutput = current
        } else {
            prevOutput = tracker.propagate(
                st, frameIndex: frameIndex, features: ff, numFrames: numFrames(frameIndex))
        }

        let newMask: MLXArray
        if let segmentPrompt {
            let heads = try interactiveHeads(features, prompt: segmentPrompt, previousLogits: nil)
            newMask = (heads.highResMasks .> 0).asType(.float32)
        } else {
            newMask = maskInput!
        }
        let interactive = ff.interactive!
        tracker.addNewMasksToExistingState(
            interactivePixFeat: tracker.getInteractivePixMem(interactive.visionFeat),
            interactiveHighResFeatures: interactive.highRes,
            propagationVisionFeat: ff.propagation!.visionFeat,
            newMasks: newMask, objIdxsInMask: [mux.totalValidEntries], objIDsInMask: [id],
            prevOutput: prevOutput,
            state: st, areMasksFromPts: segmentPrompt != nil)
        evalOutput(prevOutput)
    }

    /// Refines object `id` on a tracked frame: propagation-and-interaction mode, without previous
    /// mask logits (ruling R6: mlx-vlm's interaction-only mode supports only single-object sessions).
    func sessionRefine(
        _ s: SessionState, id: Int, frameIndex: Int, features: FrameFeatures, prompt: SegmentPrompt
    ) throws -> Mask {
        applyPendingRemovals(s)
        guard let st = s.tracker, let idx = st.multiplexState.objectIDs?.firstIndex(of: id) else {
            throw SAM31Error.unknownObject(id)
        }
        let points = try prompt.pointInputs()
        guard st.condFrameOutputs[frameIndex] != nil || st.nonCondFrameOutputs[frameIndex] != nil else {
            throw SAM31Error.invalidPrompt(
                "frame \(frameIndex) has not been tracked (or is no longer in the tracker's memory); "
                    + "propagate to it first")
        }
        let ff = trackerFeatures(features, interactive: true, propagation: true)
        let out = tracker.trackStep(
            st, frameIndex: frameIndex, isInitCondFrame: false, features: ff, pointInputs: points,
            maskInputs: nil,
            numFrames: numFrames(frameIndex), objectsToInteract: [idx])
        // Replace the conditioning entry too, so memory lookup and emission see the correction.
        if st.condFrameOutputs[frameIndex] != nil {
            st.condFrameOutputs[frameIndex] = out
            st.nonCondFrameOutputs[frameIndex] = nil
        }
        evalOutput(out)
        return Mask(logits: out.predMasks[idx, 0])
    }

    /// Propagates every object to one frame.
    private func sessionPropagate(_ s: SessionState, features frame: FrameFeatures, frameIndex: Int) throws -> TrackedFrame {
        applyPendingRemovals(s)
        guard frameIndex >= 0 else { throw SAM31Error.invalidPrompt("frame index \(frameIndex) is negative") }
        guard let st = s.tracker else {
            throw SAM31Error.invalidPrompt("the session has no objects; add one before propagating")
        }
        let ff = trackerFeatures(frame, interactive: false, propagation: true)
        let out = tracker.propagate(
            st, frameIndex: frameIndex, features: ff, numFrames: numFrames(frameIndex))
        evalOutput(out)

        return trackedFrame(st, output: out, frameIndex: frameIndex)
    }

    /// Reuse a prompted/corrected result; only unprocessed frames need propagation.
    func sessionFrame(_ s: SessionState, features: FrameFeatures, frameIndex: Int) throws -> TrackedFrame {
        applyPendingRemovals(s)
        if let st = s.tracker, let out = currentOutput(st, frameIndex: frameIndex) {
            return trackedFrame(st, output: out, frameIndex: frameIndex)
        }
        return try sessionPropagate(s, features: features, frameIndex: frameIndex)
    }

    private func trackedFrame(_ st: MultiplexTrackerState, output out: FrameOutput, frameIndex: Int) -> TrackedFrame {
        let logits = out.objectScoreLogits.asType(.float32).asArray(Float.self)
        var objects: [ObjectID: TrackedObject] = [:]
        for (i, id) in (st.multiplexState.objectIDs ?? []).enumerated() {
            objects[ObjectID(rawValue: id)] = TrackedObject(
                mask: Mask(logits: out.predMasks[i, 0]), score: sigmoidProbability(logits[i]),
                isVisible: logits[i] > 0)
        }
        return TrackedFrame(frameIndex: frameIndex, objects: objects)
    }

    /// `num_frames` for the tracker (ruling R8): `frameIndex + 1` (frames arrive one at a time, so the video length is
    /// not known), and never below 2: `_get_tpos_enc` divides by `min(num_frames, 16) - 1`, which is NaN for a
    /// 1-frame video.
    private func numFrames(_ frameIndex: Int) -> Int {
        max(frameIndex + 1, 2)
    }

    /// The stored output of `frameIndex` if it has a row for every current object (conditioning
    /// output first, as `add_mask_prompt` looks it up).
    private func currentOutput(_ st: MultiplexTrackerState, frameIndex: Int) -> FrameOutput? {
        [st.condFrameOutputs[frameIndex], st.nonCondFrameOutputs[frameIndex]].compactMap { $0 }
            .first { $0.predMasks.dim(0) == st.numObjects }
    }

    func sessionRefineMask(_ s: SessionState, id: Int, frameIndex: Int, features: FrameFeatures, mask: Mask) throws {
        applyPendingRemovals(s)
        guard let st = s.tracker, let index = st.multiplexState.objectIDs?.firstIndex(of: id) else { throw SAM31Error.unknownObject(id) }
        guard let out = currentOutput(st, frameIndex: frameIndex) else {
            throw SAM31Error.invalidPrompt("propagate to frame \(frameIndex) before refining its mask")
        }
        let ff = trackerFeatures(features, interactive: true, propagation: true)
        let interactive = ff.interactive!
        tracker.reconditionMasksInExistingState(
            interactivePixFeat: tracker.getInteractivePixMem(interactive.visionFeat),
            interactiveHighResFeatures: interactive.highRes,
            propagationVisionFeat: ff.propagation!.visionFeat,
            newMasks: modelResolutionBinaryMask(mask), objIdxsInMask: [index], objIDsInMask: [id],
            prevOutput: out, state: st)
        evalOutput(out)
    }

    /// A mask as the tracker's `(1, 1, 1008, 1008)` binary float mask input.
    private func modelResolutionBinaryMask(_ mask: Mask) -> MLXArray {
        let side = configuration.imageSize
        let logits = resizeBilinearNHWC(mask.logits.reshaped(1, mask.height, mask.width, 1), h: side, w: side)
        return (logits .> 0).asType(.float32).reshaped(1, 1, side, side)
    }

    private func evalOutput(_ out: FrameOutput) {
        let arrays =
            [out.predMasks, out.predMasksHighRes, out.objectScoreLogits]
            + [out.objPtr, out.maskmemFeatures, out.maskmemPosEnc].compactMap { $0 }
        eval(arrays)
    }

    /// Applies `SessionState.requestRemoval(_:)` requests.
    ///
    /// The multiplex state marks the objects removed and renumbers the rest; their slots stay taken,
    /// so stored memories (bucket and slot space) stay aligned. Stored per-object rows (data space) are
    /// dropped to match. Removing every object resets the session.
    private func applyPendingRemovals(_ s: SessionState) {
        let removed = s.takePendingRemovals()
        guard !removed.isEmpty, let st = s.tracker, let objectIDs = st.multiplexState.objectIDs else {
            return
        }
        let indices = Set(removed.compactMap { objectIDs.firstIndex(of: $0) })
        guard !indices.isEmpty else { return }
        if indices.count == objectIDs.count {
            s.tracker = nil
            return
        }
        let kept = objectIDs.indices.filter { !indices.contains($0) }
        let newIndex = Dictionary(uniqueKeysWithValues: kept.enumerated().map { ($1, $0) })
        st.multiplexState.removeObjects(indices.sorted())

        for out in Array(st.condFrameOutputs.values) + Array(st.nonCondFrameOutputs.values) {
            let rows = out.predMasks.dim(0)
            let keep = MultiplexTrackerModel.indexArray(kept.filter { $0 < rows })
            out.predMasks = take(out.predMasks, keep, axis: 0)
            out.predMasksHighRes = take(out.predMasksHighRes, keep, axis: 0)
            out.objectScoreLogits = take(out.objectScoreLogits, keep, axis: 0)
            out.conditioningObjects = Set(out.conditioningObjects.compactMap { newIndex[$0] })
            eval(out.predMasks, out.predMasksHighRes, out.objectScoreLogits)
        }
    }
}
