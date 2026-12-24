// Loads the converted ResNet-18 once and runs it on the phone.
// Nothing is sent over the network.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import CoreML
import Foundation

enum ClassifierError: LocalizedError {
    case modelMissing
    case badMetadata
    case badOutput

    var errorDescription: String? {
        switch self {
        case .modelMissing: return "The model file is missing from the app."
        case .badMetadata: return "The model file has no class list or image size."
        case .badOutput: return "The model returned an unexpected result."
        }
    }
}

final class WasteClassifier {
    let classes: [String]
    let imageSize: Int
    private let model: MLModel

    init(bundle: Bundle = .main) throws {
        // Xcode compiles SmartWaste.mlpackage to SmartWaste.mlmodelc.
        guard let url = bundle.url(forResource: "SmartWaste", withExtension: "mlmodelc") else {
            throw ClassifierError.modelMissing
        }
        model = try MLModel(contentsOf: url, configuration: MLModelConfiguration())

        // Written by scripts/export_coreml.py from model/config.json.
        let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        guard let list = metadata?["classes"], let size = metadata?["image_size"].flatMap(Int.init),
              let names = try? JSONDecoder().decode([String].self, from: Data(list.utf8)) else {
            throw ClassifierError.badMetadata
        }
        classes = names
        imageSize = size
    }

    /// Softmax probabilities in the order of `classes`.
    func probabilities(for image: RGBImage) throws -> [Double] {
        let small = ImageResizer.resize(image, to: imageSize)
        let side = NSNumber(value: imageSize)
        let input = try MLMultiArray(shape: [1, 3, side, side], dataType: .float32)

        // From r,g,b,r,g,b,... to all red, then all green, then all blue.
        // Scaling and normalisation happen inside the model.
        let count = imageSize * imageSize
        input.withUnsafeMutableBufferPointer(ofType: Float32.self) { values, _ in
            for index in 0..<count {
                values[index] = Float32(small.pixels[index * 3])
                values[count + index] = Float32(small.pixels[index * 3 + 1])
                values[2 * count + index] = Float32(small.pixels[index * 3 + 2])
            }
        }

        let features = try MLDictionaryFeatureProvider(dictionary: ["rgb": input])
        let result = try model.prediction(from: features)
        guard let output = result.featureValue(for: "probabilities")?.multiArrayValue,
              output.count == classes.count else {
            throw ClassifierError.badOutput
        }
        return (0..<output.count).map { output[$0].doubleValue }
    }
}
