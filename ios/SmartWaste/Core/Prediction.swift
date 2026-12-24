// The result shown on screen, and smoothing for the live camera.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.

struct Prediction: Equatable {
    struct Score: Equatable {
        let label: String
        let probability: Double
    }

    /// All classes, highest probability first.
    let scores: [Score]
    let milliseconds: Double

    /// Same interface choice as LOW_CONFIDENCE in app.py. It is not a training
    /// setting, and softmax scores are not calibrated probabilities.
    static let lowConfidence = 0.50

    init(classes: [String], probabilities: [Double], milliseconds: Double) {
        scores = zip(classes, probabilities)
            .map { Score(label: $0, probability: $1) }
            .sorted { $0.probability > $1.probability }
        self.milliseconds = milliseconds
    }

    var isUnsure: Bool { (scores.first?.probability ?? 0) < Self.lowConfidence }
}

/// Averages the last frames so the label does not jump on every camera frame.
/// Used only for the live camera; a chosen photo shows the raw model output.
struct ProbabilitySmoother {
    /// Share of the newest frame in the running average.
    let newFrameWeight: Double
    private var average: [Double]?

    init(newFrameWeight: Double = 0.35) {
        self.newFrameWeight = newFrameWeight
    }

    mutating func add(_ probabilities: [Double]) -> [Double] {
        guard let previous = average, previous.count == probabilities.count else {
            average = probabilities
            return probabilities
        }
        let next = zip(previous, probabilities).map { old, new in
            old * (1 - newFrameWeight) + new * newFrameWeight
        }
        average = next
        return next
    }

    mutating func reset() { average = nil }
}
