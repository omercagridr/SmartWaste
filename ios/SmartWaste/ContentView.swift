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
                if live.mode == .live, !live.canFindObjects {
                    Text("Objects cannot be framed on this device. The whole square is classified.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                objectList
                result
                Text("Point the camera at an item. A frame shows each object that was found; without a frame, the whole square is classified. The model always picks one of nine materials, even when the object is not waste. Educational prototype: check your local recycling rules.")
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
                ObjectFrames(objects: live.objects, color: green)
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

    /// One line per object, only when there are several.
    @ViewBuilder private var objectList: some View {
        if live.objects.count > 1 {
            VStack(alignment: .leading, spacing: 4) {
                Text("\(live.objects.count) objects").font(.headline)
                ForEach(live.objects) { object in
                    Text(object.label).font(.subheadline)
                }
            }
        }
    }

    @ViewBuilder private var result: some View {
        if let prediction = live.prediction, let best = prediction.scores.first {
            VStack(alignment: .leading, spacing: 10) {
                Text(prediction.isUnsure ? "Not sure" : best.label).font(.title.bold())
                if live.objects.count > 1 {
                    Text("Result for the largest object").font(.subheadline).foregroundStyle(.secondary)
                }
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

/// A frame and a label around every object, drawn over the camera image.
private struct ObjectFrames: View {
    let objects: [DetectedObject]
    let color: Color

    var body: some View {
        GeometryReader { area in
            ForEach(objects) { object in
                let width = object.box.width * area.size.width
                let height = object.box.height * area.size.height
                let labelFitsAbove = object.box.minY * area.size.height > 30
                RoundedRectangle(cornerRadius: 8)
                    .stroke(frameColor(object), lineWidth: 3)
                    .overlay(alignment: .topLeading) {
                        Text(object.label)
                            .font(.caption.bold())
                            .foregroundStyle(.white)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(frameColor(object), in: RoundedRectangle(cornerRadius: 6))
                            .fixedSize()
                            .padding(labelFitsAbove ? 0 : 4)
                            .transaction { $0.animation = nil }   // no blending of old and new text
                            // Above the frame when there is room, so the label does not hide the object.
                            .alignmentGuide(.top) { labelFitsAbove ? $0[.bottom] + 4 : $0[.top] }
                    }
                    .frame(width: width, height: height)
                    .position(x: object.box.midX * area.size.width, y: object.box.midY * area.size.height)
            }
        }
        .animation(.linear(duration: 0.12), value: objects)
        .allowsHitTesting(false)
    }

    private func frameColor(_ object: DetectedObject) -> Color {
        object.prediction.isUnsure ? .gray : color
    }
}

private extension DetectedObject {
    var label: String {
        guard let best = prediction.scores.first else { return "" }
        let percent = best.probability.formatted(.percent.precision(.fractionLength(0)))
        return "\(prediction.isUnsure ? "Not sure" : best.label) \(percent)"
    }
}
