// SPDX-License-Identifier: Apache-2.0
// FrameCodec.swift — channels-last frame tensor → H.264 MP4 with a 48 kHz stereo AAC track (pure AVFoundation).
// From xocialize/ltx-2-mlx-swift (Apache-2.0, see ../../LICENSE-ltx-2-mlx-swift and ../../PORTED-FROM.md), modified for
// Arsenal: writes straight to the request's output file, no profiler notes, no self-test or engine-actor entry point.

import AVFoundation
import CoreGraphics
import CoreMedia
import Foundation
import MLX

enum FrameCodecError: Error {
    case pixelBufferAllocation
    case writerSetup(String)
    case badFrames(String)
    case appendFailed(String)
    case writeIncomplete(String)
}

/// One channels-last frame [H, W, 3] in [-1, 1] → interleaved **BGRA** bytes.
///
/// The channel reverse (RGB→BGR) and the opaque alpha plane are done **on-device**, so the host
/// receives bytes already in the pixel buffer's layout and only has to bulk-copy them. The former
/// version returned RGB and repacked to BGRA with a per-pixel scalar loop on the CPU — ~43.6 M
/// iterations at 704×512×121f, for work the GPU does in one kernel. See `GAP-ANALYSIS.md` §3c
/// (this loop was a Swift-only regression: the Python oracle does a single bulk `memoryview`
/// copy) and `SPEED-PLAN.md` S2 step 2.
private func bgraBytes(_ frame: MLXArray) -> (bytes: [UInt8], width: Int, height: Int) {
    let h = frame.dim(0), w = frame.dim(1)
    let scaled = clip((frame.asType(.float32) + 1) * Float(127.5), min: 0, max: 255)
    let bgr = MLX.take(scaled, MLXArray([2, 1, 0] as [Int32]), axis: -1) // RGB → BGR
    let alpha = MLXArray.ones([h, w, 1]) * Float(255)
    let bgra = MLX.concatenated([bgr, alpha], axis: -1).asType(.uint8) // [H, W, 4]
    eval(bgra)
    return (bgra.asArray(UInt8.self), w, h)
}

/// Copy already-BGRA bytes into a pooled pixel buffer — one `memcpy` per row (or one for the
/// whole plane when the pool hands back a tightly-packed buffer).
private func pixelBuffer(bgra: [UInt8], width: Int, height: Int, pool: CVPixelBufferPool) throws -> CVPixelBuffer {
    var out: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, pool, &out)
    guard let buffer = out else { throw FrameCodecError.pixelBufferAllocation }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    let rowBytes = width * 4
    bgra.withUnsafeBufferPointer { src in
        guard let s = src.baseAddress else { return }
        if stride == rowBytes {
            memcpy(base, s, height * rowBytes)
        } else {
            for y in 0..<height {
                memcpy(base + y * stride, s + y * rowBytes, rowBytes)
            }
        }
    }
    return buffer
}

/// Streams frames (and the audio track, first) into an MP4 at `url`.
///
/// Concurrency: a plain class, NOT actor-bound — the pipeline drives it from ONE isolation context
/// through synchronous sink closures (`LTX2Pipeline.StreamingSinks`), and binding it to an actor
/// would make those closures uncallable. `@unchecked Sendable` per the fleet idiom for
/// single-context GPU/AV-state classes; do not share an instance across concurrent contexts.
final class MP4StreamWriter: @unchecked Sendable {
    private let url: URL
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let audioInput: AVAssetWriterInput?
    private let audioSampleRate: Double
    private let frameDuration: CMTime
    private var frameIndex = 0
    private var audioAttached = false
    private var finished = false

    /// **Defaults to the HARDWARE VideoToolbox H.264 encoder** (SPEED-PLAN S2 step 1); the former
    /// software default was a misdiagnosis artifact of the interleave deadlock. `software: true`
    /// or `LTX_ENCODE=software` opts back into the software-only encoder.
    init(
        url: URL, width: Int, height: Int, fps: Double,
        expectAudio: Bool, audioSampleRate: Double = 48000,
        software: Bool = false
    ) throws {
        self.url = url
        self.audioSampleRate = audioSampleRate

        // env overrides the param: LTX_ENCODE = "hardware" | "software" | (unset → the `software` arg).
        let env = ProcessInfo.processInfo.environment["LTX_ENCODE"]
        let forceSoftware = env == "software" || (env != "hardware" && software)
        var videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height
        ]
        if forceSoftware {
            videoSettings[AVVideoEncoderSpecificationKey] =
                [
                    "EnableHardwareAcceleratedVideoEncoder": false,
                    "RequireSoftwareOnlyVideoEncoder": true
                ] as [String: Any]
        }
        writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        input.expectsMediaDataInRealTime = false
        adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height
            ])
        guard writer.canAdd(input) else { throw FrameCodecError.writerSetup("cannot add input") }
        writer.add(input)

        if expectAudio {
            let ai = AVAssetWriterInput(
                mediaType: .audio,
                outputSettings: [
                    AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: audioSampleRate,
                    AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 192_000
                ])
            ai.expectsMediaDataInRealTime = false
            if writer.canAdd(ai) { writer.add(ai); audioInput = ai } else { audioInput = nil }
        } else {
            audioInput = nil
        }

        guard writer.startWriting() else {
            throw FrameCodecError.writerSetup(writer.error?.localizedDescription ?? "startWriting")
        }
        writer.startSession(atSourceTime: .zero)
        frameDuration = CMTime(value: CMTimeValue((600.0 / fps).rounded()), timescale: 600)
    }

    /// AUDIO FIRST — the load-bearing ordering (see the class doc). Must be called before the
    /// first `appendSync` whenever the writer was created with `expectAudio: true`; passing `nil`
    /// (e.g. the pipeline produced no waveform) closes the track empty so the interleaver never
    /// waits on it.
    func attachAudio(_ waveform: MLXArray?) throws {
        guard !audioAttached else { return }
        audioAttached = true
        guard let audioInput else { return }
        if let waveform {
            let buffer = try audioSampleBuffer(waveform, sampleRate: audioSampleRate)
            var waited = 0.0
            while !audioInput.isReadyForMoreMediaData {
                usleep(2000); waited += 0.002
                if waited > 90 { throw FrameCodecError.appendFailed("audio input not ready for 90s") }
            }
            guard audioInput.append(buffer) else {
                throw FrameCodecError.appendFailed("audio err=\(String(describing: writer.error))")
            }
        }
        audioInput.markAsFinished()
    }

    /// Append a channels-last chunk `[1, t, H, W, 3]` in [-1, 1]. Frame timestamps continue from
    /// the running total, so chunk boundaries are invisible in the output timeline.
    func appendSync(framesChunk frames: MLXArray, totalFrames: Int? = nil) throws {
        guard !finished else { throw FrameCodecError.appendFailed("append after finish") }
        guard audioInput == nil || audioAttached else {
            throw FrameCodecError.appendFailed("attachAudio must precede the first video frame (interleave deadlock)")
        }
        guard frames.ndim == 5, frames.dim(1) > 0 else {
            throw FrameCodecError.badFrames("expected [1,t,H,W,3], got \(frames.shape)")
        }
        let t = frames.dim(1)
        let total = totalFrames ?? (frameIndex + t)
        for i in 0..<t {
            let (bytes, fw, fh) = bgraBytes(frames[0, i, 0..., 0..., 0...])
            guard let pool = adaptor.pixelBufferPool else { throw FrameCodecError.writerSetup("no pool") }
            let buffer = try pixelBuffer(bgra: bytes, width: fw, height: fh, pool: pool)
            // Bounded wait: a stall here must be a loud, localized error, never a silent forever-spin.
            var waited = 0.0
            while !input.isReadyForMoreMediaData {
                if writer.status == .failed {
                    throw FrameCodecError.appendFailed("writer FAILED at frame \(frameIndex)/\(total): \(String(describing: writer.error))")
                }
                usleep(2000); waited += 0.002
                if waited > 90 {
                    throw FrameCodecError.appendFailed(
                        "encoder stalled at frame \(frameIndex)/\(total): isReadyForMoreMediaData=false for 90s (writer.status=\(writer.status.rawValue)). If audio is present this smells like the AVAssetWriter interleave deadlock — audio must be appended BEFORE the video frames."
                    )
                }
            }
            guard adaptor.append(buffer, withPresentationTime: CMTimeMultiply(frameDuration, multiplier: Int32(frameIndex))) else {
                throw FrameCodecError.appendFailed("frame \(frameIndex)/\(total) err=\(String(describing: writer.error))")
            }
            frameIndex += 1
        }
    }

    /// Close the video track and finalize the container at `url`.
    func finish() async throws {
        guard !finished else { throw FrameCodecError.appendFailed("finish called twice") }
        finished = true
        input.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed, FileManager.default.fileExists(atPath: url.path) else {
            throw FrameCodecError.writeIncomplete("status=\(writer.status.rawValue) err=\(String(describing: writer.error))")
        }
    }

    /// Abandon the file (cancellation or a failed run).
    func cancel() { if !finished { finished = true; writer.cancelWriting() } }
}

/// Build an LPCM CMSampleBuffer from a stereo waveform [1, 2, T] in [-1, 1] (interleaved 16-bit).
private func audioSampleBuffer(_ audio: MLXArray, sampleRate: Double) throws -> CMSampleBuffer {
    let frames = audio.dim(2)
    // (1,2,T) → (T,2) interleaved → int16 [2T]
    let stereo = MLX.stacked([audio[0, 0, 0...], audio[0, 1, 0...]], axis: -1) // (T,2)
    let i16 = (clip(stereo, min: -1, max: 1) * Float(32767)).asType(.int16).reshaped(-1)
    eval(i16)
    let samples = i16.asArray(Int16.self)
    let dataSize = samples.count * MemoryLayout<Int16>.size

    var asbd = AudioStreamBasicDescription(
        mSampleRate: sampleRate, mFormatID: kAudioFormatLinearPCM,
        mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
        mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4,
        mChannelsPerFrame: 2, mBitsPerChannel: 16, mReserved: 0)
    var formatDesc: CMAudioFormatDescription?
    CMAudioFormatDescriptionCreate(
        allocator: kCFAllocatorDefault, asbd: &asbd,
        layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil,
        extensions: nil, formatDescriptionOut: &formatDesc)

    var blockBuffer: CMBlockBuffer?
    CMBlockBufferCreateWithMemoryBlock(
        allocator: kCFAllocatorDefault, memoryBlock: nil,
        blockLength: dataSize, blockAllocator: kCFAllocatorDefault,
        customBlockSource: nil, offsetToData: 0, dataLength: dataSize,
        flags: 0, blockBufferOut: &blockBuffer)
    try samples.withUnsafeBytes { raw in
        let status = CMBlockBufferReplaceDataBytes(
            with: raw.baseAddress!, blockBuffer: blockBuffer!,
            offsetIntoDestination: 0, dataLength: dataSize)
        guard status == kCMBlockBufferNoErr else { throw FrameCodecError.appendFailed("CMBlockBuffer \(status)") }
    }

    var sampleBuffer: CMSampleBuffer?
    var timing = CMSampleTimingInfo(
        duration: CMTime(value: 1, timescale: CMTimeScale(sampleRate)),
        presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
    var sampleSize = 4
    CMSampleBufferCreate(
        allocator: kCFAllocatorDefault, dataBuffer: blockBuffer, dataReady: true,
        makeDataReadyCallback: nil, refcon: nil, formatDescription: formatDesc,
        sampleCount: CMItemCount(frames), sampleTimingEntryCount: 1, sampleTimingArray: &timing,
        sampleSizeEntryCount: 1, sampleSizeArray: &sampleSize, sampleBufferOut: &sampleBuffer)
    guard let buf = sampleBuffer else { throw FrameCodecError.appendFailed("CMSampleBufferCreate") }
    return buf
}
