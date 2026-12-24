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
    ///
    /// Vision often returns only the object that stands out most. When it finds
    /// exactly one, the areas beside it are searched once more.
    static func boxes(in image: RGBImage) throws -> [CGRect] {
        var found = try search(image)
        guard found.count == 1, let main = found.first else { return found }
        for area in MaskBoxes.areas(beside: main) {
            let left = Int(area.minX * Double(image.width))
            let top = Int(area.minY * Double(image.height))
            let width = min(Int(area.width * Double(image.width)), image.width - left)
            let height = min(Int(area.height * Double(image.height)), image.height - top)
            let part = ObjectCrop.cut(image, left: left, top: top, width: width, height: height)
            for box in try search(part) {
                let whole = CGRect(x: area.minX + box.minX * area.width, y: area.minY + box.minY * area.height,
                                   width: box.width * area.width, height: box.height * area.height)
                if whole.width * whole.height >= MaskBoxes.minimumArea, !MaskBoxes.looksLikeFurniture(whole),
                   !found.contains(where: { ObjectTracker.overlap($0, whole) > 0.3 }) {
                    found.append(whole)
                }
            }
        }
        return Array(found.prefix(MaskBoxes.maximumObjects))
    }

    private static func search(_ image: RGBImage) throws -> [CGRect] {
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
