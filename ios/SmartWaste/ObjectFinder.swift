// Finds where the objects are. It does not know what they are.
//
// The trained ResNet-18 only learned class names, not positions. The boxes come
// from Apple's Vision framework, which runs on the phone and separates
// foreground objects from the background. Its model was not trained in this
// project, and the accuracy of the boxes has not been measured. ResNet-18 then
// classifies each object, so only the labels come from the SmartWaste model.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import CoreGraphics
import Foundation
import Vision

enum ObjectFinder {
    /// Boxes from large to small. Empty when nothing stands out, for example
    /// when one item fills the whole square.
    static func boxes(in image: RGBImage) throws -> [CGRect] {
        guard let picture = cgImage(from: image) else { return [] }
        let request = VNGenerateForegroundInstanceMaskRequest()
        try VNImageRequestHandler(cgImage: picture).perform([request])
        guard let mask = request.results?.first?.instanceMask,
              CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent8 else { return [] }

        CVPixelBufferLockBaseAddress(mask, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(mask) else { return [] }
        let height = CVPixelBufferGetHeight(mask)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(mask)
        let labels = UnsafeRawBufferPointer(start: base, count: bytesPerRow * height)
        return MaskBoxes.boxes(labels: labels, width: CVPixelBufferGetWidth(mask),
                               height: height, bytesPerRow: bytesPerRow)
    }

    private static func cgImage(from image: RGBImage) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(image.pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 24,
                       bytesPerRow: image.width * 3, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
