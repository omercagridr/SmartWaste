// Connects the camera, the model and the screen.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import AVFoundation
import UIKit

final class LiveClassifier: NSObject, ObservableObject {
    enum Mode: Equatable {
        case starting
        case live
        case paused
        case photo(UIImage)
        case cameraDenied
        case noCamera
        case failed(String)
    }

    // Changed only on the main thread, because the screen reads them.
    @Published private(set) var mode: Mode = .starting
    @Published private(set) var prediction: Prediction?
    @Published var message: String?

    let session = AVCaptureSession()

    /// Everything below is used only on this queue, so frames, photos and
    /// camera changes never run at the same time.
    private let queue = DispatchQueue(label: "smartwaste.camera")
    private var classifier: WasteClassifier?
    private var cameraReady = false
    private var acceptsFrames = false
    private var smoother = ProbabilitySmoother()
    private var lastFrameTime = 0.0
    /// About eight predictions per second: looks live without heating the phone.
    private let secondsBetweenPredictions = 0.12

    // MARK: Called by the screen (main thread)

    func start() {
        guard mode == .starting else { return }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startCamera()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                granted ? self.startCamera() : self.loadModelOnly(then: .cameraDenied)
            }
        default:
            loadModelOnly(then: .cameraDenied)
        }
    }

    func pause() {
        mode = .paused
        queue.async {
            self.acceptsFrames = false
            self.session.stopRunning()   // the preview keeps showing the last frame
        }
    }

    func resume() {
        mode = .starting
        prediction = nil
        start()
    }

    func classifyPhoto(_ data: Data) {
        message = nil
        queue.async {
            guard let classifier = self.classifier else { return }
            do {
                let photo = try ImageInput.photo(from: data)
                self.acceptsFrames = false
                self.session.stopRunning()
                let result = try self.predict(photo.pixels, with: classifier, smooth: false)
                self.onMain {
                    self.mode = .photo(photo.preview)
                    self.prediction = result
                }
            } catch {
                self.onMain { self.message = error.localizedDescription }
            }
        }
    }

    // MARK: Camera queue

    private func startCamera() {
        queue.async {
            do {
                if self.classifier == nil { self.classifier = try WasteClassifier() }
                if !self.cameraReady { self.cameraReady = try self.configureSession() }
            } catch {
                self.onMain { self.mode = .failed(error.localizedDescription) }
                return
            }
            guard self.cameraReady else {
                self.onMain { self.mode = .noCamera }
                return
            }
            self.smoother.reset()
            self.acceptsFrames = true
            self.session.startRunning()
            self.onMain { self.mode = .live }
        }
    }

    private func loadModelOnly(then nextMode: Mode) {
        queue.async {
            do {
                if self.classifier == nil { self.classifier = try WasteClassifier() }
                self.onMain { self.mode = nextMode }
            } catch {
                self.onMain { self.mode = .failed(error.localizedDescription) }
            }
        }
    }

    /// Returns false when there is no camera, for example in the simulator.
    private func configureSession() throws -> Bool {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            return false
        }
        let input = try AVCaptureDeviceInput(device: camera)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)

        session.beginConfiguration()
        defer { session.commitConfiguration() }
        // Plain sRGB colours, not the wider iPhone range the model never saw.
        session.automaticallyConfiguresCaptureDeviceForWideColor = false
        guard session.canAddInput(input), session.canAddOutput(output) else { return false }
        session.addInput(input)
        session.addOutput(output)
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }

        // The app is portrait only, so frames are always turned by 90 degrees.
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        return true
    }

    private func predict(_ image: RGBImage, with classifier: WasteClassifier, smooth: Bool) throws -> Prediction {
        let start = CACurrentMediaTime()
        var values = try classifier.probabilities(for: image)
        let milliseconds = (CACurrentMediaTime() - start) * 1000
        if smooth { values = smoother.add(values) }
        return Prediction(classes: classifier.classes, probabilities: values, milliseconds: milliseconds)
    }

    private func onMain(_ work: @escaping () -> Void) {
        DispatchQueue.main.async(execute: work)
    }
}

extension LiveClassifier: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let now = CACurrentMediaTime()
        guard acceptsFrames, now - lastFrameTime >= secondsBetweenPredictions,
              let classifier, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              let image = ImageInput.centerSquare(of: buffer) else { return }
        lastFrameTime = now
        do {
            let result = try predict(image, with: classifier, smooth: true)
            // Ignore a late result if the user has just paused.
            onMain { if self.mode == .live { self.prediction = result } }
        } catch {
            acceptsFrames = false
            onMain { self.mode = .failed(error.localizedDescription) }
        }
    }
}
