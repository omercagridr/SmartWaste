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
    /// differ a little: up to 0.0005 with the current model (paper photo, simulator)
    /// and up to 0.011 with the first one. This test prints the differences and
    /// only requires the same top class. The live camera does not use JPEG.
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

    func testUnsureResultNamesTwoMaterials() {
        func title(_ glass: Double, _ plastic: Double) -> String {
            Prediction(classes: ["Glass", "Paper", "Plastic"], probabilities: [glass, 0.02, plastic],
                       milliseconds: 0).title
        }
        XCTAssertEqual(title(0.43, 0.55), "Glass or Plastic?")
        XCTAssertEqual(title(0.55, 0.43), "Glass or Plastic?")
        XCTAssertEqual(title(0.70, 0.28), "Glass")
        XCTAssertEqual(title(0.60, 0.38), "Glass")   // exactly at the limit counts as sure
    }

    func testCropIsSquareAndStaysInsideTheImage() {
        // Every pixel stores its own column and row, so the crop position can be checked.
        var image = RGBImage(width: 100, height: 100, pixels: [])
        for y in 0..<100 { for x in 0..<100 { image.pixels += [UInt8(x), UInt8(y), 0] } }

        let middle = ObjectCrop.square(around: CGRect(x: 0.4, y: 0.3, width: 0.2, height: 0.4), in: image)
        XCTAssertEqual([middle.width, middle.height], [48, 48])   // 1.2 times 40 pixels
        XCTAssertEqual(Array(middle.pixels.prefix(2)), [26, 26])
        XCTAssertEqual(middle.pixels.count, 48 * 48 * 3)

        let corner = ObjectCrop.square(around: CGRect(x: 0.8, y: 0.8, width: 0.2, height: 0.2), in: image)
        XCTAssertEqual(Array(corner.pixels.suffix(3)), [99, 99, 0])
        let everything = ObjectCrop.square(around: CGRect(x: 0, y: 0, width: 1, height: 1), in: image)
        XCTAssertEqual(everything, image)
    }

    func testMaskBoxesAreSortedAndIgnoreNoise() {
        // 10 x 10 mask with two extra bytes per row: object 1 is 2 x 3, object 2
        // is 5 x 4, and object 3 is a single pixel (1% of the square).
        var mask = [UInt8](repeating: 0, count: 12 * 10)
        for y in 0..<3 { for x in 1..<3 { mask[y * 12 + x] = 1 } }
        for y in 5..<9 { for x in 4..<9 { mask[y * 12 + x] = 2 } }
        mask[9 * 12] = 3
        let boxes = mask.withUnsafeBytes { MaskBoxes.boxes(labels: $0, width: 10, height: 10, bytesPerRow: 12) }
        XCTAssertEqual(boxes, [CGRect(x: 0.4, y: 0.5, width: 0.5, height: 0.4),
                               CGRect(x: 0.1, y: 0, width: 0.2, height: 0.3)])
    }

    func testAreasBesideAnObject() {
        let bottle = CGRect(x: 0.5, y: 0.1, width: 0.2, height: 0.6)
        let areas = MaskBoxes.areas(beside: bottle)
        XCTAssertEqual(areas.count, 2)
        XCTAssertEqual(areas.first, CGRect(x: 0, y: 0, width: 0.5, height: 1))
        XCTAssertTrue(areas.allSatisfy { ObjectTracker.overlap($0, bottle) < 1e-9 })
        XCTAssertTrue(MaskBoxes.looksLikeFurniture(CGRect(x: 0, y: 0.6, width: 0.7, height: 0.4)))
        XCTAssertFalse(MaskBoxes.looksLikeFurniture(CGRect(x: 0.2, y: 0.6, width: 0.3, height: 0.4)))
    }

    func testTrackerKeepsIdsAndForgetsLostObjects() {
        var tracker = ObjectTracker()
        let left = CGRect(x: 0.1, y: 0.1, width: 0.3, height: 0.3)
        let right = CGRect(x: 0.6, y: 0.6, width: 0.3, height: 0.3)
        func ids(_ boxes: [CGRect]) -> [Int] {
            tracker.update(boxes: boxes, classes: ["a", "b"]) { _ in [0.9, 0.1] }.map(\.id)
        }
        XCTAssertEqual(ids([left, right]), [0, 1])
        XCTAssertEqual(ids([right, left.offsetBy(dx: 0.02, dy: 0)]), [1, 0])
        XCTAssertEqual(ids([right]), [1, 0])   // briefly lost: still shown
        XCTAssertEqual(ids([right]), [1, 0])
        XCTAssertEqual(ids([right]), [1])      // lost for longer: gone
    }

    func testObjectFinderFramesTheBottle() throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("Vision's foreground mask needs a real iPhone")
        #else
        // The glass bottle covers roughly x 0.41...0.86 and y 0.41...0.83 of the photo.
        let photo = try ImageInput.photo(from: file("trashnet_glass1.jpg"))
        let boxes = try ObjectFinder.boxes(in: photo.pixels)
        XCTAssertEqual(boxes.count, 1)
        let bottle = CGRect(x: 0.41, y: 0.41, width: 0.45, height: 0.42)
        XCTAssertGreaterThan(ObjectTracker.overlap(try XCTUnwrap(boxes.first), bottle), 0.8)
        #endif
    }

    /// Time for a whole live frame: find the objects, then classify each one.
    /// Uses one photo, and a 720 x 720 picture made of three photos.
    func testLiveFrameSpeed() throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("Vision's foreground mask needs a real iPhone")
        #else
        let classifier = try WasteClassifier()
        let photos = try ["glass", "metal", "paper"].map {
            ImageResizer.resize(try ImageInput.photo(from: file("trashnet_\($0)1.png")).pixels, to: 360)
        }
        var several = RGBImage(width: 720, height: 720, pixels: [UInt8](repeating: 215, count: 720 * 720 * 3))
        for (photo, corner) in zip(photos, [(0, 0), (360, 0), (180, 360)]) {
            for y in 0..<360 {
                let target = ((corner.1 + y) * 720 + corner.0) * 3
                several.pixels.replaceSubrange(target..<(target + 360 * 3), with: photo.pixels[(y * 360 * 3)..<((y + 1) * 360 * 3)])
            }
        }
        for image in [ImageResizer.resize(photos[0], to: 720), several] {
            var times: [Double] = []
            var count = 0
            for _ in 0..<21 {
                let start = Date()
                let boxes = try ObjectFinder.boxes(in: image)
                for box in boxes { _ = try classifier.probabilities(for: ObjectCrop.square(around: box, in: image)) }
                times.append(Date().timeIntervalSince(start) * 1000)
                count = boxes.count
            }
            times.removeFirst()   // the first call is slower
            print("LIVE FRAME with \(count) object(s): median \(times.sorted()[10]) ms, slowest \(times.max()!) ms")
            XCTAssertGreaterThanOrEqual(count, 1)
        }
        #endif
    }

    func testSpeed() throws {
        let classifier = try WasteClassifier()
        let photo = try ImageInput.photo(from: file("trashnet_glass1.jpg"))
        _ = try classifier.probabilities(for: photo.pixels)   // the first call is slower
        measure { _ = try? classifier.probabilities(for: photo.pixels) }
    }
}
