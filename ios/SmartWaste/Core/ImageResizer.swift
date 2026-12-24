// Resizes an image exactly like the training notebook did.
//
// The notebook and the Flask app resize with Pillow's bilinear filter. When an
// image gets smaller, Pillow averages over all source pixels (antialiasing),
// while the ready-made iOS resizers use other filters and give slightly
// different pixels. To keep training and serving the same, this file repeats
// Pillow's method: one horizontal pass, then one vertical pass, with
// fixed-point weights and rounding to 8 bits after each pass.
//
// Method follows Pillow's src/libImaging/Resample.c (MIT-CMU licence).
// AI use: written with help from Claude (Anthropic) for Milestone 4.

/// RGB image, 8 bits per channel, row by row: r, g, b, r, g, b, ...
struct RGBImage: Equatable {
    var width: Int
    var height: Int
    var pixels: [UInt8]
}

enum ImageResizer {
    private static let precisionBits = 22

    /// For every output position: the first source index and its weights.
    private struct Weights {
        var starts: [Int] = []
        var counts: [Int] = []
        var values: [Int] = []   // `stride` values for each output position
        var stride = 0
    }

    private static func triangleWeights(from inputSize: Int, to outputSize: Int) -> Weights {
        let scale = Double(inputSize) / Double(outputSize)
        let filterScale = max(scale, 1)      // wider filter only when shrinking
        let support = filterScale            // the triangle filter has radius 1
        var weights = Weights()
        weights.stride = Int(support.rounded(.up)) * 2 + 1

        for position in 0..<outputSize {
            let center = (Double(position) + 0.5) * scale
            let start = max(0, Int(center - support + 0.5))
            let end = min(inputSize, Int(center + support + 0.5))
            var row = (start..<end).map { index -> Double in
                let distance = abs((Double(index) - center + 0.5) / filterScale)
                return distance < 1 ? 1 - distance : 0
            }
            let total = row.reduce(0, +)
            if total != 0 { row = row.map { $0 / total } }

            weights.starts.append(start)
            weights.counts.append(row.count)
            let fixed = row.map { Int(0.5 + $0 * Double(1 << precisionBits)) }
            weights.values += fixed + Array(repeating: 0, count: weights.stride - fixed.count)
        }
        return weights
    }

    /// Stretches the whole image to `size` x `size`, like transforms.Resize((224, 224)).
    static func resize(_ image: RGBImage, to size: Int) -> RGBImage {
        let horizontal = image.width == size ? image : resizeRows(of: image, to: size)
        return horizontal.height == size ? horizontal : resizeColumns(of: horizontal, to: size)
    }

    private static func resizeRows(of image: RGBImage, to newWidth: Int) -> RGBImage {
        resample(image, weights: triangleWeights(from: image.width, to: newWidth),
                 newWidth: newWidth, newHeight: image.height, alongRows: true)
    }

    private static func resizeColumns(of image: RGBImage, to newHeight: Int) -> RGBImage {
        resample(image, weights: triangleWeights(from: image.height, to: newHeight),
                 newWidth: image.width, newHeight: newHeight, alongRows: false)
    }

    private static func resample(_ image: RGBImage, weights: Weights,
                                 newWidth: Int, newHeight: Int, alongRows: Bool) -> RGBImage {
        // Distance in bytes between two neighbouring source pixels.
        let step = alongRows ? 3 : image.width * 3
        var output = [UInt8](repeating: 0, count: newWidth * newHeight * 3)
        output.withUnsafeMutableBufferPointer { out in
            image.pixels.withUnsafeBufferPointer { source in
                for y in 0..<newHeight {
                    for x in 0..<newWidth {
                        let entry = alongRows ? x : y
                        let start = weights.starts[entry]
                        let first = alongRows ? (y * image.width + start) * 3
                                              : (start * image.width + x) * 3
                        var red = 1 << (precisionBits - 1)   // adds 0.5 for rounding
                        var green = red
                        var blue = red
                        for k in 0..<weights.counts[entry] {
                            let weight = weights.values[entry * weights.stride + k]
                            let byte = first + k * step
                            red += Int(source[byte]) * weight
                            green += Int(source[byte + 1]) * weight
                            blue += Int(source[byte + 2]) * weight
                        }
                        let target = (y * newWidth + x) * 3
                        out[target] = clamp(red)
                        out[target + 1] = clamp(green)
                        out[target + 2] = clamp(blue)
                    }
                }
            }
        }
        return RGBImage(width: newWidth, height: newHeight, pixels: output)
    }

    private static func clamp(_ value: Int) -> UInt8 {
        UInt8(max(0, min(255, value >> precisionBits)))
    }
}
