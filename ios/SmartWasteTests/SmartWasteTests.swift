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

    /// Largest difference from the notebook for every reference photo, and
    /// whether the top class is the same.
    private func compare(fileType: String) throws -> [(name: String, worst: Double, sameTopClass: Bool)] {
        let reference = try JSONDecoder().decode(Reference.self, from: file("parity_reference.json"))
        let classifier = try WasteClassifier()
        XCTAssertEqual(classifier.classes, reference.classes)
        XCTAssertGreaterThanOrEqual(reference.images.count, 3)

        return try reference.images.map { jpgName, expected in
            let name = jpgName.replacingOccurrences(of: ".jpg", with: fileType)
            let photo = try ImageInput.photo(from: file(name))
            let actual = try classifier.probabilities(for: photo.pixels)
            let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? 1
            print("PARITY \(name): largest difference \(worst)")
            return (name, worst, actual.firstIndex(of: actual.max()!) == expected.firstIndex(of: expected.max()!))
        }
    }

    /// The PNG files hold the pixels that Pillow decoded from the JPEG photos.
    /// With the same pixels, the app must match the notebook as closely as the
    /// Flask app does (same tolerance as tests/test_parity.py).
    func testProbabilitiesMatchNotebook() throws {
        for result in try compare(fileType: ".png") {
            XCTAssertLessThan(result.worst, 1e-3, result.name)
        }
    }

    /// iOS decodes JPEG files slightly differently from Pillow, so the numbers
    /// differ by up to about 0.011 (paper photo, simulator, iOS 27.3). This test
    /// prints the differences and only requires the same top class. The live
    /// camera does not use JPEG.
    func testJPEGPhotosGiveSameTopClass() throws {
        for result in try compare(fileType: ".jpg") {
            XCTAssertTrue(result.sameTopClass, result.name)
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
