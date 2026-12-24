# SmartWaste — waste material classification

SmartWaste is a small Flask web app that takes a photo of one waste item and predicts its main material (one of nine RealWaste categories), together with the model's confidence. It runs locally on a laptop CPU and does not need the internet once it is installed. It is an educational prototype for the MSc module *Deep Learning Applications* (CMP020L016), not a recycling guide.

## Model and data

- **Baseline:** the same pretrained ResNet-18 with the whole backbone frozen and only the new 9-class layer trained (lr 1e-3, up to 5 epochs). It shows what ImageNet features give without any fine-tuning.
- **Model:** ResNet-18 pretrained on ImageNet (torchvision), last layer replaced with a 9-class linear layer. Partial fine-tuning: `layer4` (lr 1e-5) and `fc` (lr 5e-4), AdamW, cross-entropy, BatchNorm statistics kept frozen. Selected by validation macro-F1.
- **Data:** RealWaste [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/908/realwaste), 4,752 photos, 9 classes, licence listed by UCI as CC BY 4.0. The dataset is not included in this repository; the training notebook downloads it.
- **Split:** group-aware 70/15/15 split (3,325 / 713 / 714), seed 42. The test set has not been used yet.
- **Validation results** (713 validation images, not the test set):

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline: ResNet-18, frozen backbone (only `fc` trained) | 0.7574 | 0.7558 |
| **ResNet-18, partial fine-tuning (used in the app)** | **0.8233** | **0.8344** |

Re-running the notebook on Colab (13 Dec 2026, after removing the old HOG + SVM cells) gave the same validation results and a byte-identical `resnet18_partial.pth` (SHA-256 below), so the fixed seeds and deterministic cuDNN settings made the training reproducible on the same Colab setup.

The main validation errors (see `results/validation_confusion_matrix.png`): 13 plastic images predicted as glass and 12 glass as plastic, 10 metal as plastic, 10 plastic and 10 textile images as miscellaneous trash. Miscellaneous Trash has the lowest F1 (0.68). The partial model's validation macro-F1 was still rising at epoch 6, so a longer schedule might help; I have not tested that.

`results/` holds the comparison table, training histories, curves, confusion matrix and the split manifest (which image is in which split) from this run.

Training notebook: `notebook/SmartWaste_training.ipynb` (outputs retained) — [Colab link](https://colab.research.google.com/drive/1Xq6ne3CHeYQFku-VsRmTMOTVdXaqlQAy?usp=sharing)
Parity notebook: `notebook/parity_reference.ipynb` — [Colab link](https://colab.research.google.com/drive/1MJe63NM4YqrSjCb2ANgq8f0zioWND9-d?usp=sharing)

## Project structure

```
app.py                  Flask routes and upload checks only
src/model.py            builds ResNet-18 from config.json and loads the weights
src/preprocessing.py    the same validation transform as the notebook
src/inference.py        Predictor: loads the model once, predict()
templates/, static/     the web page
model/                  config.json, classes.json, resnet18_partial.pth
tests/                  smoke, invalid input and parity tests
scripts/measure_latency.py   CPU timing for one prediction
scripts/export_coreml.py     converts the trained weights for the iPhone app
ios/                    iPhone app (SwiftUI + Core ML), see "iPhone app"
notebook/               training notebook and parity_reference.ipynb
results/                metrics, curves, confusion matrix, split manifest
docs/screenshots/       interface screenshots used in the Milestone 3 document
```

How a request flows: browser → `POST /predict` in `app.py` (checks the file) → `Predictor.predict()` in `src/inference.py` → `src/preprocessing.py` (EXIF rotation, RGB, resize 224×224, ImageNet normalisation) → ResNet-18 in `src/model.py` → softmax → page shows the top class, confidence and top-3 scores.

## Model files

`model/` holds the artefacts exported by the training notebook (Section 2 writes `classes.json`, Section 9 writes `config.json`, and the training loop in Section 6 saves the best `state_dict` as `resnet18_partial.pth`). The weights file is about 45 MB, so it is stored in the repository (GitHub's limit is 100 MB).

SHA-256 of `resnet18_partial.pth`: `ebbdd36b812a23e10949794662800261ff13fd31c396f8f4fe47b9bb5c454b33`

The app reads image size, normalisation values, class order and the weights file name from these files. Nothing the training decided is typed into the app code.

## Setup and run

Python 3.12 or newer. On a Mac: Apple Silicon and macOS 14 or newer (torch 2.14.1 has no Intel-Mac wheels); use `python3` if `python` is not found.

Tested on a MacBook Pro (Apple M5 Pro, macOS 27.2.1, Python 3.13.13) in Terminal:

```bash
cd ~/Desktop
git clone https://github.com/omercagridr/SmartWaste.git
cd SmartWaste
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -v
python app.py
```

Then open http://127.0.0.1:5050 in a browser.

On Linux, `pip install torch` downloads the large CUDA build. The CPU-only build is smaller:
`pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu` before the line above.

## Testing

```bash
python -m pytest -v
```

- `tests/test_smoke.py` — model loads on CPU in eval mode, probabilities sum to 1, the page renders, an upload returns a prediction.
- `tests/test_invalid_inputs.py` — no file, empty file, `.txt` file, a corrupt file named `.jpg`, a file over 10 MB. Each gets a message and status 400/413, never a crash.
- `tests/test_parity.py` — compares the app with the notebook (see below). Skipped until the reference file exists.

On the MacBook: `12 passed, 3 skipped in 0.73s` before the parity reference was added (full output in `results/m3_evidence/pytest_output_macbook.txt`), and the 3 parity tests then passed separately. `tests/parity_images/parity_reference.json` is now in the repository, so a fresh clone runs all 15 tests.

### Parity with the notebook

1. Open `notebook/parity_reference.ipynb` in Colab, upload the three model files and the three photos in `tests/parity_images/`, run all cells.
2. Put the downloaded `parity_reference.json` in `tests/parity_images/`.
3. `python -m pytest tests/test_parity.py -v -s` — passes if every class probability differs by less than 0.001.

Notebook on Colab (CPU runtime, torch 2.14.1+cpu) against the app's `src/` code on the MacBook (torch 2.14.1, arm64):

| Photo | Notebook top class | App top class | Largest difference over 9 classes |
|---|---|---|---:|
| `trashnet_glass1.jpg` | Glass 0.9686 | Glass 0.969 | 1.12e-08 |
| `trashnet_metal1.jpg` | Metal 0.5477 | Metal 0.548 | 5.96e-07 |
| `trashnet_paper1.jpg` | Cardboard 0.9134 | Cardboard 0.913 | 1.49e-07 |

All differences are at least three orders of magnitude below the 0.001 tolerance. Outputs: `results/m3_evidence/parity_colab_output.txt` and `parity_output_macbook.txt`.

### Unseen photos (not from RealWaste)

Five TrashNet photos (MIT licence, see `tests/unseen_images/SOURCE.md`), one per shared class, chosen by a fixed rule before running the model. Predictions from the app's inference code:

| Photo | Actual | Prediction | Confidence | Correct? |
|---|---|---|---:|---|
| `trashnet_glass1.jpg` | Glass | Glass | 0.969 | yes |
| `trashnet_metal1.jpg` | Metal | Metal | 0.548 | yes (Glass 0.442 close behind) |
| `trashnet_paper1.jpg` | Paper | Cardboard | 0.913 | no |
| `trashnet_plastic1.jpg` | Plastic | Cardboard | 0.583 | no |
| `trashnet_cardboard1.jpg` | Cardboard | Miscellaneous Trash | 0.424 | no (flagged as low confidence) |

These came from my development container; the MacBook gave the same glass prediction (0.969) in the latency run, and parity shows the two machines agree to below 1e-6. Two of five are correct, far below the validation accuracy. TrashNet photos show single items on a plain white background, unlike RealWaste's landfill photos, so this is a clear domain-shift effect. The confident paper → cardboard error shows why the confidence should not be read as a probability.

### CPU inference time

```bash
python scripts/measure_latency.py path/to/photo.jpg
```

Reports the median of 30 predictions after 5 warm-up runs (preprocessing + forward pass).

Development container (Linux, 4-thread Intel Xeon @ 2.30 GHz, Python 3.13, torch 2.14.1), `trashnet_glass1.jpg`: model load 0.12 s, median 15.6 ms per prediction (min 14.8, max 25.7 ms).

MacBook Pro, Apple M5 Pro, macOS 27.2.1, Python 3.13.13, torch 2.14.1 (5 threads), same photo: model load 0.15 s, **median 9.2 ms** per prediction (mean 9.3, min 9.1, max 10.2 ms). Output: `results/m3_evidence/latency_output_macbook.txt`.

## iPhone app

`ios/` is an iPhone version of the same classifier. It shows the live camera, draws a frame around the objects it finds, and updates the predictions up to about eight times per second. The model runs on the phone with Core ML: no server, no internet, and no image leaves the device. It is an addition to the Flask app, which stays the main application.

**Run it** (needs a Mac with Xcode and an iPhone with iOS 17 or newer):

1. Open `ios/SmartWaste.xcodeproj` in Xcode.
2. Select the SmartWaste target, *Signing & Capabilities*, and choose your team. A free Apple Account works; the app then has to be installed again after 7 days. If Xcode says the bundle identifier is taken, change it.
3. Connect the iPhone, select it at the top of the window and press Run (Cmd+R). The first time, iOS asks you to turn on Developer Mode and to trust the developer.
4. Tests: Product > Test (Cmd+U). They also run in the simulator, which has no camera but can classify a chosen photo.

**How it works:** camera frame → centre square (the area shown on screen) → Apple's Vision framework finds up to four foreground objects → a square cut-out around each object → resize to 224×224 → Core ML model → average over the last frames → frame and label on the picture, top 3 classes below. Without an object, the whole square is classified and no frame is drawn. A chosen photo is always classified as a whole.

- `scripts/export_coreml.py` converts `resnet18_partial.pth`. There is no retraining. Normalisation and softmax are inside the converted model, and the class names and image size are stored in it. The converted model is in the repository, so this script is only needed again if the weights change (`scripts/requirements-coreml.txt`, separate environment).
- `ImageResizer.swift` repeats Pillow's bilinear resize, because the iOS resizers give different pixels from the training notebook.
- Parity: the converted model matches the notebook when it gets the same pixels (`tests/parity_images/*.png`, the JPEG photos as decoded by Pillow; tolerance 0.001). iOS decodes JPEG files slightly differently from Pillow, so a chosen JPEG photo can differ more: up to 0.0071 on an iPhone 14 Pro Max (iOS 26.6, metal photo) and up to 0.0113 in the simulator (iOS 27.3, paper photo). The top class was the same for all three photos.
- Speed on the iPhone 14 Pro Max: mean 15 ms per prediction in the first test run and 12 ms in the second (resize + model, 10 runs each, same photo). With object boxes, one frame takes a median of 44 ms with one object and 83 ms with three (20 runs on still pictures).
- The cut-out is 1.9 times the longer side of the object, because the training photos show items with a lot of background. On the 713 RealWaste validation photos the whole photo gives 82.3% accuracy, this cut-out 81.3% and a tight one (1.2) 79.8%. The size was chosen on the same validation photos.
- All 11 app tests pass on the phone. In the simulator 9 pass and the 2 box tests are skipped, because they need a real phone. Output in `results/m4_evidence/`.
- The live camera shows a running average so the label does not flicker. A chosen photo shows the raw model output.

**The boxes do not come from the trained model.** ResNet-18 only learned class names. The boxes come from Apple's `VNGenerateForegroundInstanceMaskRequest`, which was not trained in this project and finds any foreground object, not only waste. ResNet-18 then names each cut-out and always chooses one of the nine classes, even for something that is not waste. No detection accuracy has been measured. The simulator does not support the boxes.

## Limitations

- One label per photo: the model does not detect or separate several objects in one image. Only the iPhone app's live camera frames objects, using Apple's Vision framework.
- Trained on RealWaste photos from one Australian landfill site, so lighting, backgrounds and object types differ from home photos. On five TrashNet photos (white background) only two were correct, well below the validation score.
- On 750 TrashNet photos (150 for each of five shared classes) the model is right in only 46.9% of cases, and calls 78 of 150 plastic items glass (`results/m4_evidence/trashnet_domain_shift.txt`). `notebook/SmartWaste_retraining.ipynb` tests ways to improve this; it has not been run yet.
- Glass and plastic are often confused, and Miscellaneous Trash is the weakest class (validation F1 about 0.68).
- The confidence is a softmax score, not a calibrated probability. Scores under 50% are flagged on the page.
- The reported numbers are validation results; the final test evaluation comes later.
- It does not know local recycling rules.

## Roadmap

Milestone 4 (final submission, due 8 January 2027):

- [ ] Evaluate the final model once on the held-out test set (714 images) and report accuracy, macro-F1 and the confusion matrix
- [ ] Repeat training with several random seeds and report mean ± standard deviation
- [ ] Ablation study (for example augmentation on/off, frozen vs. partial fine-tuning)
- [ ] Error analysis of misclassified images
- [ ] Critical related-work review and comparison with published RealWaste results
- [ ] Final report in the IEEE conference template (at most 10 pages), with GitHub, Colab and video links under the author line
- [ ] Mobile app: classify waste live from the phone camera, running the model on the device (code in `ios/`; runs on the iPhone, live camera still to be tried on real items)
- [ ] 10–15 minute demo video (unlisted YouTube link)

## Credits and AI use

- ResNet-18 architecture and ImageNet weights: torchvision (BSD-3-Clause). RealWaste dataset: Single et al., 2023, UCI, CC BY 4.0.
- Unseen test photos: TrashNet (G. Thung and M. Yang, 2016), MIT licence.
- Flask upload handling follows the Flask documentation (file uploads pattern).
- Generative AI: ChatGPT helped with the Milestone 2 notebook, and Claude (Anthropic) helped write the Milestone 3 app structure, tests and this README, and the Milestone 4 iPhone app and Core ML export. I reviewed, ran and tested the code myself; all reported results come from my own runs.
