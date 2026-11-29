import Foundation

struct NemoDecodingLogic {
    struct RNNTReductionResult: Sendable {
        let nextTime: Int
        let nextNewSymbols: Int
        let emittedToken: Bool
    }

    struct TDTReductionResult: Sendable {
        let nextTime: Int
        let nextNewSymbols: Int
        let jump: Int
        let emittedToken: Bool
    }

    static func tdtStep(
        predictedToken: Int,
        blankToken: Int,
        decisionIndex: Int,
        durations: [Int],
        time: Int,
        newSymbols: Int,
        maxSymbols: Int?
    ) -> TDTReductionResult {
        let jump = durations.indices.contains(decisionIndex) ? durations[decisionIndex] : 1
        var nextTime = time + jump
        var nextNewSymbols = newSymbols + 1

        if jump != 0 {
            nextNewSymbols = 0
        } else if let maxSymbols, nextNewSymbols >= maxSymbols {
            nextTime += 1
            nextNewSymbols = 0
        }

        return TDTReductionResult(
            nextTime: nextTime,
            nextNewSymbols: nextNewSymbols,
            jump: jump,
            emittedToken: predictedToken != blankToken
        )
    }

}
