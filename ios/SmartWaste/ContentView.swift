// The only screen: camera on top, prediction below.
//
// AI use: written with help from Claude (Anthropic) for Milestone 4.
import PhotosUI
import SwiftUI

struct ContentView: View {
    @StateObject private var live = LiveClassifier()
    @State private var pickedItem: PhotosPickerItem?

    private let green = Color(red: 0.18, green: 0.42, blue: 0.25)

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("SmartWaste").font(.largeTitle.bold()).foregroundStyle(green)
                picture
                buttons
                if let message = live.message {
                    Text(message).foregroundStyle(.red)
                }
                result
                Text("Point the camera at one item and fill the square with it. The model always picks one of nine materials, even when there is no waste in the picture. Educational prototype: check your local recycling rules.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .padding()
        }
        .onAppear { live.start() }
        .onChange(of: pickedItem) { _, item in
            guard let item else { return }
            pickedItem = nil   // so the same photo can be chosen again
            Task {
                if let data = try? await item.loadTransferable(type: Data.self) {
                    live.classifyPhoto(data)
                } else {
                    live.message = ImageInputError.unreadableImage.localizedDescription
                }
            }
        }
    }

    private var picture: some View {
        ZStack {
            Color.black
            switch live.mode {
            case .starting:
                CameraPreview(session: live.session)
                ProgressView().tint(.white)
            case .live, .paused:
                CameraPreview(session: live.session)
            case .photo(let image):
                Image(uiImage: image).resizable().scaledToFit()
            case .cameraDenied:
                VStack(spacing: 12) {
                    notice("Camera access is off. Allow it in Settings, or choose a photo.")
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.white)
                }
            case .noCamera:
                notice("No camera was found. You can still choose a photo.")
            case .failed(let reason):
                notice(reason)
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private func notice(_ text: String) -> some View {
        Text(text).foregroundStyle(.white).multilineTextAlignment(.center).padding()
    }

    private var buttons: some View {
        HStack {
            switch live.mode {
            case .live:
                Button("Pause", systemImage: "pause.fill") { live.pause() }
                    .buttonStyle(.borderedProminent)
            case .paused, .photo:
                Button("Live camera", systemImage: "camera.fill") { live.resume() }
                    .buttonStyle(.borderedProminent)
            default:
                EmptyView()
            }
            PhotosPicker(selection: $pickedItem, matching: .images) {
                Label("Choose photo", systemImage: "photo")
            }
            .buttonStyle(.bordered)
        }
        .tint(green)
    }

    @ViewBuilder private var result: some View {
        if let prediction = live.prediction, let best = prediction.scores.first {
            VStack(alignment: .leading, spacing: 10) {
                Text(prediction.isUnsure ? "Not sure" : best.label).font(.title.bold())
                if prediction.isUnsure {
                    Text("Best guess: \(best.label). Move closer, use more light or a plain background.")
                        .font(.subheadline)
                }
                ForEach(prediction.scores.prefix(3), id: \.label) { score in
                    HStack {
                        Text(score.label).frame(width: 150, alignment: .leading)
                        ProgressView(value: min(max(score.probability, 0), 1)).tint(green)
                        Text(score.probability, format: .percent.precision(.fractionLength(0)))
                            .monospacedDigit()
                            .frame(width: 48, alignment: .trailing)
                    }
                    .font(.subheadline)
                }
                Text("\(prediction.milliseconds, specifier: "%.0f") ms on this device, offline")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}
