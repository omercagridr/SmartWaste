// Runs in the simulator or on the phone: Xcode, Product > Test (Cmd+U).
// The images and expected numbers are the ones from tests/parity_images, which
// notebook/parity_reference.ipynb produced on Colab.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import XCTest
@testable import SmartWaste

final class SmartWasteTests: XCTestCase {
    private struct Reference: Decodable {
        let classes: [String]
        let images: [String: [Double]]
    }

    private var testBundle: Bundle { Bundle(for: Self.self) }

    private func file(_ name: String) throws -> Data {
        let url = try XCTUnwrap(testBundle.url(forResource: name, withExtension: nil), "\(name) is not in the test bundle")
        return try Data(contentsOf: url)
    }

    func testProbabilitiesMatchNotebook() throws {
        let reference = try JSONDecoder().decode(Reference.self, from: file("parity_reference.json"))
        let classifier = try WasteClassifier()
        XCTAssertEqual(classifier.classes, reference.classes)
        XCTAssertGreaterThanOrEqual(reference.images.count, 3)

        for (name, expected) in reference.images {
            let photo = try ImageInput.photo(from: file(name))
            let actual = try classifier.probabilities(for: photo.pixels)
            let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? 1
            print("PARITY \(name): largest difference \(worst)")
            // Two to three decimal places, as in the brief. iOS and Pillow
            // decode JPEG files slightly differently, so it is not exactly 0.
            XCTAssertLessThan(worst, 0.01, name)
        }
    }

    func testInvalidFileIsRejected() {
        XCTAssertThrowsError(try ImageInput.photo(from: Data("not an image".utf8)))
        XCTAssertThrowsError(try ImageInput.photo(from: Data()))
    }

    func testVerySmallImageStillWorks() throws {
        let classifier = try WasteClassifier()
        let result = try classifier.probabilities(for: RGBImage(width: 1, height: 1, pixels: [120, 130, 140]))
        XCTAssertEqual(result.reduce(0, +), 1, accuracy: 1e-3)
    }

    func testSmootherAveragesAndResets() {
        var smoother = ProbabilitySmoother(newFrameWeight: 0.5)
        XCTAssertEqual(smoother.add([1, 0]), [1, 0])
        XCTAssertEqual(smoother.add([0, 1]), [0.5, 0.5])
        smoother.reset()
        XCTAssertEqual(smoother.add([0, 1]), [0, 1])
    }

    func testSpeed() throws {
        let classifier = try WasteClassifier()
        let photo = try ImageInput.photo(from: file("trashnet_glass1.jpg"))
        _ = try classifier.probabilities(for: photo.pixels)   // the first call is slower
        measure { _ = try? classifier.probabilities(for: photo.pixels) }
    }
}
