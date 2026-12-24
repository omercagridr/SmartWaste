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

    /// Below this the app names two materials instead of one. It is an interface
    /// choice, a little stricter than LOW_CONFIDENCE (0.50) in app.py, because live
    /// pictures are often blurred. Softmax scores are not calibrated probabilities.
    static let lowConfidence = 0.60

    init(classes: [String], probabilities: [Double], milliseconds: Double) {
        scores = zip(classes, probabilities)
            .map { Score(label: $0, probability: $1) }
            .sorted { $0.probability > $1.probability }
        self.milliseconds = milliseconds
    }

    var isUnsure: Bool { (scores.first?.probability ?? 0) < Self.lowConfidence }

    /// The best class, or "Glass or Plastic?" when the model is unsure. The two
    /// names are in alphabetical order, so they do not swap from frame to frame.
    var title: String {
        guard isUnsure, scores.count > 1 else { return scores.first?.label ?? "" }
        return scores.prefix(2).map(\.label).sorted().joined(separator: " or ") + "?"
    }
}

/// Averages the last frames so the label does not jump on every camera frame.
/// Used only for the live camera; a chosen photo shows the raw model output.
struct ProbabilitySmoother {
    /// Share of the newest frame in the running average.
    let newFrameWeight: Double
    private var average: [Double]?

    init(newFrameWeight: Double = 0.2) {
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
