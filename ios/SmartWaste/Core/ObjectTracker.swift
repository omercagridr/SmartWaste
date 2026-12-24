// The steps between Apple's object mask and the frames on the screen: boxes,
// square cut-outs for the classifier, and following objects between frames.
//
// Boxes use the visible square as 0...1, with (0, 0) at the top left.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import CoreGraphics

/// One framed object on the screen.
struct DetectedObject: Identifiable, Equatable {
    let id: Int
    let box: CGRect
    let prediction: Prediction
}

enum MaskBoxes {
    static let maximumObjects = 4
    /// Smaller boxes (share of the square) are mostly noise.
    static let minimumArea = 0.02

    /// Boxes from large to small. In the mask, 0 is background and 1, 2, 3, ...
    /// are the separate objects.
    static func boxes(labels: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int) -> [CGRect] {
        var edges: [UInt8: (left: Int, top: Int, right: Int, bottom: Int)] = [:]
        for y in 0..<height {
            var x = 0
            while x < width {
                let label = labels[y * bytesPerRow + x]
                let start = x
                while x < width, labels[y * bytesPerRow + x] == label { x += 1 }
                guard label != 0 else { continue }
                let old = edges[label] ?? (start, y, x, y + 1)
                edges[label] = (min(old.left, start), min(old.top, y), max(old.right, x), y + 1)
            }
        }
        let boxes = edges.values.map { edge in
            CGRect(x: Double(edge.left) / Double(width), y: Double(edge.top) / Double(height),
                   width: Double(edge.right - edge.left) / Double(width),
                   height: Double(edge.bottom - edge.top) / Double(height))
        }
        return Array(boxes.filter { $0.width * $0.height >= minimumArea }
            .sorted { $0.width * $0.height > $1.width * $1.height }
            .prefix(maximumObjects))
    }

    /// The two largest areas beside a found object, where Vision looks again.
    static func areas(beside box: CGRect) -> [CGRect] {
        let sides = [CGRect(x: 0, y: 0, width: box.minX, height: 1),
                     CGRect(x: box.maxX, y: 0, width: 1 - box.maxX, height: 1),
                     CGRect(x: 0, y: 0, width: 1, height: box.minY),
                     CGRect(x: 0, y: box.maxY, width: 1, height: 1 - box.maxY)]
        return Array(sides.filter { min($0.width, $0.height) >= 0.25 }
            .sorted { $0.width * $0.height > $1.width * $1.height }
            .prefix(2))
    }

    /// Tables and cupboards usually run out of the picture on two sides or more.
    static func looksLikeFurniture(_ box: CGRect) -> Bool {
        let edge = 0.01
        return [box.minX < edge, box.minY < edge, box.maxX > 1 - edge, box.maxY > 1 - edge]
            .filter { $0 }.count >= 2
    }
}

enum ObjectCrop {
    /// Side of the cut-out compared with the longer side of the object. With the
    /// retrained model, 1.2 and 1.9 are almost equal on the 713 RealWaste validation
    /// photos (88.4% and 88.8%), but around a tall bottle in a room 1.9 takes in
    /// most of the scene, and the model then names the background.
    static let margin = 1.2

    /// The square of pixels around a box that the classifier gets. It is a
    /// square so the object is not stretched, and it always stays inside the image.
    static func square(around box: CGRect, in image: RGBImage) -> RGBImage {
        let width = Double(image.width)
        let height = Double(image.height)
        let longest = max(box.width * width, box.height * height)
        let side = max(1, min(Int((longest * margin).rounded()), min(image.width, image.height)))
        let left = min(max(0, Int(box.midX * width) - side / 2), image.width - side)
        let top = min(max(0, Int(box.midY * height) - side / 2), image.height - side)

        return cut(image, left: left, top: top, width: side, height: side)
    }

    static func cut(_ image: RGBImage, left: Int, top: Int, width: Int, height: Int) -> RGBImage {
        var pixels: [UInt8] = []
        pixels.reserveCapacity(width * height * 3)
        for y in top..<(top + height) {
            let start = (y * image.width + left) * 3
            pixels += image.pixels[start..<(start + width * 3)]
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }
}

/// Gives an object the same id while it moves, so its label can be averaged
/// over frames and its frame does not jump.
struct ObjectTracker {
    private struct Track {
        let id: Int
        var box: CGRect
        var smoother = ProbabilitySmoother()
        var last: Prediction
        var missed = 0
    }

    private var tracks: [Track] = []
    private var nextID = 0
    private let minimumOverlap = 0.3
    /// A frame stays this many predictions longer when the object is briefly lost.
    private let allowedMisses = 2

    /// `classify` returns the raw probabilities for one box.
    mutating func update(boxes: [CGRect], classes: [String],
                         classify: (CGRect) throws -> [Double]) rethrows -> [DetectedObject] {
        var old = tracks
        var updated: [Track] = []
        for box in boxes {
            let raw = try classify(box)
            let match = old.indices
                .map { (index: $0, overlap: Self.overlap(old[$0].box, box)) }
                .filter { $0.overlap >= minimumOverlap }
                .max { $0.overlap < $1.overlap }
            if let match {
                var track = old.remove(at: match.index)
                track.box = Self.average(track.box, box)
                track.last = Prediction(classes: classes, probabilities: track.smoother.add(raw), milliseconds: 0)
                track.missed = 0
                updated.append(track)
            } else {
                var smoother = ProbabilitySmoother()
                let first = Prediction(classes: classes, probabilities: smoother.add(raw), milliseconds: 0)
                updated.append(Track(id: nextID, box: box, smoother: smoother, last: first))
                nextID += 1
            }
        }
        for var track in old where track.missed < allowedMisses {
            track.missed += 1
            updated.append(track)
        }
        tracks = updated
        return tracks.map { DetectedObject(id: $0.id, box: $0.box, prediction: $0.last) }
    }

    mutating func reset() { tracks = [] }

    /// Intersection over union: 1 for the same box, 0 for boxes that do not touch.
    static func overlap(_ a: CGRect, _ b: CGRect) -> Double {
        let shared = a.intersection(b)
        guard !shared.isNull else { return 0 }
        let common = shared.width * shared.height
        let total = a.width * a.height + b.width * b.height - common
        return total > 0 ? common / total : 0
    }

    private static func average(_ a: CGRect, _ b: CGRect) -> CGRect {
        CGRect(x: (a.minX + b.minX) / 2, y: (a.minY + b.minY) / 2,
               width: (a.width + b.width) / 2, height: (a.height + b.height) / 2)
    }
}
