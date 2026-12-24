// Turns camera frames and photos into plain RGB pixels.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import CoreVideo
import Foundation
import ImageIO
import UIKit

enum ImageInputError: LocalizedError {
    case unreadableImage

    var errorDescription: String? { "The file could not be read as an image." }
}

enum ImageInput {
    /// The centre square of a BGRA camera frame. This is the part shown on
    /// screen, and RealWaste photos are also square, so nothing gets stretched.
    static func centerSquare(of buffer: CVPixelBuffer) -> RGBImage? {
        guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }

        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let side = min(width, height)
        let left = (width - side) / 2
        let top = (height - side) / 2
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        let source = base.assumingMemoryBound(to: UInt8.self)

        var pixels = [UInt8](repeating: 0, count: side * side * 3)
        pixels.withUnsafeMutableBufferPointer { out in
            var target = 0
            for y in 0..<side {
                var byte = (top + y) * bytesPerRow + left * 4
                for _ in 0..<side {
                    out[target] = source[byte + 2]       // red
                    out[target + 1] = source[byte + 1]   // green
                    out[target + 2] = source[byte]       // blue
                    target += 3
                    byte += 4
                }
            }
        }
        return RGBImage(width: side, height: side, pixels: pixels)
    }

    /// A whole photo, turned upright with its EXIF flag, as src/preprocessing.py does.
    static func photo(from data: Data) throws -> (pixels: RGBImage, preview: UIImage) {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let preview = UIImage(data: data) else {
            throw ImageInputError.unreadableImage
        }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let flag = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value ?? 1
        let orientation = CGImagePropertyOrientation(rawValue: flag) ?? .up
        guard let stored = rgbPixels(of: image) else { throw ImageInputError.unreadableImage }
        return (upright(stored, orientation: orientation), preview)
    }

    /// Pixels exactly as stored in the file. Drawing in the image's own colour
    /// space avoids a colour conversion, because Pillow does not do one either.
    private static func rgbPixels(of image: CGImage) -> RGBImage? {
        let width = image.width
        let height = image.height
        var space = CGColorSpace(name: CGColorSpace.sRGB)!
        if let own = image.colorSpace, own.model == .rgb, own.supportsOutput { space = own }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width * 4, space: space,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }

        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        for index in 0..<(width * height) {
            pixels[index * 3] = rgba[index * 4]
            pixels[index * 3 + 1] = rgba[index * 4 + 1]
            pixels[index * 3 + 2] = rgba[index * 4 + 2]
        }
        return RGBImage(width: width, height: height, pixels: pixels)
    }

    private static func upright(_ image: RGBImage, orientation: CGImagePropertyOrientation) -> RGBImage {
        if orientation == .up { return image }
        let w = image.width
        let h = image.height
        let swapsSides = [.left, .leftMirrored, .right, .rightMirrored].contains(orientation)
        let newWidth = swapsSides ? h : w
        let newHeight = swapsSides ? w : h

        var pixels = [UInt8](repeating: 0, count: image.pixels.count)
        for y in 0..<newHeight {
            for x in 0..<newWidth {
                // Which stored pixel belongs at (x, y) of the upright photo.
                let (sx, sy): (Int, Int)
                switch orientation {
                case .up: (sx, sy) = (x, y)
                case .upMirrored: (sx, sy) = (w - 1 - x, y)
                case .down: (sx, sy) = (w - 1 - x, h - 1 - y)
                case .downMirrored: (sx, sy) = (x, h - 1 - y)
                case .leftMirrored: (sx, sy) = (y, x)
                case .right: (sx, sy) = (y, h - 1 - x)
                case .rightMirrored: (sx, sy) = (w - 1 - y, h - 1 - x)
                case .left: (sx, sy) = (w - 1 - y, x)
                }
                let from = (sy * w + sx) * 3
                let to = (y * newWidth + x) * 3
                pixels[to] = image.pixels[from]
                pixels[to + 1] = image.pixels[from + 1]
                pixels[to + 2] = image.pixels[from + 2]
            }
        }
        return RGBImage(width: newWidth, height: newHeight, pixels: pixels)
    }
}
