# SmartWaste — waste material classification

SmartWaste names the material of a waste item (one of nine RealWaste categories) and shows how confident the model is. One trained ResNet-18 runs in two applications:

- **iPhone app (`ios/`):** classifies the live camera image on the phone and draws a frame around each object. See [iPhone app](#iphone-app).
- **Web app (`app.py`, Flask):** classifies an uploaded photo on a laptop CPU.

Both work without the internet once installed. This is an educational prototype for the MSc module *Deep Learning Applications* (CMP020L016), not a recycling guide.

## Model and data

- **Model in the app (`resnet18_v2.pth`):** ResNet-18 pretrained on ImageNet (torchvision) with a new 9-class layer. `layer3` and `layer4` (lr 5e-5) and `fc` (lr 5e-4) are fine-tuned for up to 15 epochs with AdamW and cross-entropy. BatchNorm statistics stay frozen.
- **RealWaste:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/908/realwaste), 4,752 photos, 9 classes, licence listed by UCI as CC BY 4.0. Group-aware 70/15/15 split (3,325 / 713 / 714), seed 42.
- **TrashNet:** [garythung/trashnet](https://github.com/garythung/trashnet), MIT licence, 2,390 photos from the five classes that also exist in RealWaste. Split 1,672 / 357 / 361. Photos that look almost the same stay in the same part.
- Neither dataset is in this repository; the notebooks download them. The RealWaste test photos were used once, for the final evaluation below. On the TrashNet side there are two exceptions: the five unseen photos below are part of its test set, and 113 of the 750 photos that were used to check the first model (next section) later fell into it. No retrained model was selected on them.

### First model and why it was replaced

The Milestone 2 model (`notebook/SmartWaste_training.ipynb`) was trained on RealWaste only:

| First models, 713 RealWaste validation photos | Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline: ResNet-18, frozen backbone (only `fc` trained) | 0.7574 | 0.7558 |
| ResNet-18, partial fine-tuning (`layer4` + `fc`, 6 epochs) | 0.8233 | 0.8344 |

On 750 TrashNet photos the second one was right in only 46.9% of cases, and called 78 of 150 plastic items glass (`results/m4_evidence/trashnet_domain_shift.txt`). RealWaste photos all come from one facility, so this is a domain shift problem.

### Ablation (`notebook/SmartWaste_retraining.ipynb`)

Validation results, one seed. The run with the highest mean macro-F1 of the two validation sets was chosen, a rule fixed before training.

| Run | RealWaste val (713) accuracy / macro-F1 | TrashNet val (357) accuracy / macro-F1 |
|---|---:|---:|
| A: original recipe | 0.8079 / 0.8187 | 0.5182 / 0.5224 |
| B: longer training, also `layer3` | 0.8612 / 0.8692 | 0.4006 / 0.4218 |
| C: B + stronger augmentation | 0.8822 / 0.8907 | 0.5294 / 0.5231 |
| **D: C + TrashNet training photos (used in the app)** | **0.8906 / 0.8928** | **0.9272 / 0.9271** |

- Run B (longer training, `layer3` also trained, higher backbone learning rate) helped on RealWaste but made TrashNet worse. It changes three things at once, so the effect cannot be put down to one of them. Stronger augmentation won that loss back. Only photos from the second dataset brought a large gain there.
- In run D, 4 of 152 RealWaste and 2 of 68 TrashNet plastic photos were called glass (run A: 11 and 36).
- TrashNet is now part of the training data, so its score no longer shows how the model does in a new setting. Photos from a phone are still an open test.

`results/retraining/` holds the curves, confusion matrices, history and TrashNet split of these runs. `results/final_test/` holds the final test. The files directly in `results/` belong to the first model.

### Final test (`notebook/SmartWaste_final_test.ipynb`)

Mean ± sample standard deviation over seeds 42, 43 and 44, on photos that were not used for training or model selection:

| Configuration | RealWaste test (714) accuracy / macro-F1 | TrashNet test (361) accuracy / macro-F1 |
|---|---:|---:|
| Frozen backbone (baseline) | 0.734 ± 0.014 / 0.736 ± 0.011 | 0.457 ± 0.022 / 0.481 ± 0.031 |
| A: original recipe | 0.800 ± 0.014 / 0.801 ± 0.012 | 0.468 ± 0.012 / 0.479 ± 0.023 |
| **D: final recipe** | **0.882 ± 0.006 / 0.883 ± 0.007** | **0.925 ± 0.013 / 0.922 ± 0.013** |

The model in the app (D, seed 42) has an accuracy of 0.888 (95% bootstrap interval 0.866 to 0.912) and macro-F1 of 0.891 on RealWaste, and 0.911 (0.881 to 0.939) and 0.908 on TrashNet. The most common RealWaste errors are plastic called metal (10), glass called plastic (9) and paper called cardboard (6). Of the 80 RealWaste errors, 20 have a confidence of 95% or more, and the 50% limit on the web page flags only 7. The model was not changed after this evaluation. Tables and figures: `results/final_test/`.

Retraining notebook (current model): `notebook/SmartWaste_retraining.ipynb` (outputs retained) — [Colab link](https://colab.research.google.com/drive/1HgoZDVCo-2wZm0euhOmt3_csBa-KasD1?usp=sharing)
Final test notebook: `notebook/SmartWaste_final_test.ipynb` (outputs retained) — [Colab link](https://colab.research.google.com/drive/1kUmZ3x9mKXMjUoVELzXu_x_ZR-EeXtRD?usp=sharing)
Training notebook (first model): `notebook/SmartWaste_training.ipynb` (outputs retained) — [Colab link](https://colab.research.google.com/drive/1Xq6ne3CHeYQFku-VsRmTMOTVdXaqlQAy?usp=sharing)
Parity notebook: `notebook/parity_reference.ipynb` (current model, outputs retained) — [Colab link](https://colab.research.google.com/drive/1iny_RXeItt4tUYijVcndFEpqFP3AAeti?usp=sharing)

## Project structure

```
app.py                  Flask routes and upload checks only
src/model.py            builds ResNet-18 from config.json and loads the weights
src/preprocessing.py    the same validation transform as the notebook
src/inference.py        Predictor: loads the model once, predict()
templates/, static/     the web page
model/                  config.json, classes.json, resnet18_v2.pth
tests/                  smoke, invalid input and parity tests
scripts/measure_latency.py   CPU timing for one prediction
scripts/export_coreml.py     converts the trained weights for the iPhone app
ios/                    iPhone app (SwiftUI + Core ML), see "iPhone app"
notebook/               training notebook and parity_reference.ipynb
results/                metrics, curves, confusion matrix, split manifest
docs/screenshots/       interface screenshots (`fig*`: Milestone 3, first model; `m4_*`: current model)
```

How a request flows: browser → `POST /predict` in `app.py` (checks the file) → `Predictor.predict()` in `src/inference.py` → `src/preprocessing.py` (EXIF rotation, RGB, resize 224×224, ImageNet normalisation) → ResNet-18 in `src/model.py` → softmax → page shows the top class, confidence and top-3 scores.

## Model files

`model/` holds the files exported by Section 7 of the retraining notebook. The weights file is about 45 MB, so it is stored in the repository (GitHub's limit is 100 MB).

SHA-256 of `resnet18_v2.pth`: `7798fefdb780be294ee27c53cc22c0c6240a99df348c058c86f4bbd4f685cef5`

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

On the MacBook, with the current model: `15 passed in 0.27s`.

### Parity with the notebook

1. Open `notebook/parity_reference.ipynb` in Colab, upload the three model files and the three photos in `tests/parity_images/`, run all cells.
2. Put the downloaded `parity_reference.json` in `tests/parity_images/`.
3. `python -m pytest tests/test_parity.py -v -s` — passes if every class probability differs by less than 0.001.

Notebook on Colab (CPU runtime, torch 2.14.1+cpu) against the app's `src/` code on the MacBook (torch 2.14.1, arm64):

| Photo | Notebook top class | App top class | Largest difference over 9 classes |
|---|---|---|---:|
| `trashnet_glass1.jpg` | Glass 0.9980 | Glass 0.998 | 1.14e-08 |
| `trashnet_metal1.jpg` | Metal 0.9999 | Metal 1.000 | 7.13e-10 |
| `trashnet_paper1.jpg` | Paper 0.9958 | Paper 0.996 | 1.72e-08 |

All differences are far below the 0.001 tolerance. Output: `results/m4_evidence/parity_and_latency_v2.txt`. The outputs for the first model are in `results/m3_evidence/`.

### Unseen photos (not from RealWaste)

Five TrashNet photos (MIT licence, see `tests/unseen_images/SOURCE.md`), one per shared class, chosen by a fixed rule before running the model. Predictions from the app's inference code:

| Photo | Actual | First model | Current model |
|---|---|---|---|
| `trashnet_glass1.jpg` | Glass | Glass 0.969 | Glass 0.998 |
| `trashnet_metal1.jpg` | Metal | Metal 0.548 | Metal 1.000 |
| `trashnet_paper1.jpg` | Paper | **Cardboard 0.913 (wrong)** | Paper 0.996 |
| `trashnet_plastic1.jpg` | Plastic | **Cardboard 0.583 (wrong)** | **Glass 0.967 (wrong)** |
| `trashnet_cardboard1.jpg` | Cardboard | **Miscellaneous Trash 0.424 (wrong)** | Cardboard 1.000 |

The five photos were not used for training or model selection. But the current model has seen other TrashNet photos, so four out of five does not prove that it works in a new setting. The plastic photo is a confident mistake: the confidence should not be read as a probability.

### CPU inference time

```bash
python scripts/measure_latency.py path/to/photo.jpg
```

Reports the median of 30 predictions after 5 warm-up runs (preprocessing + forward pass).

Development container, first model (Linux, 4-thread Intel Xeon @ 2.30 GHz, Python 3.13, torch 2.14.1), `trashnet_glass1.jpg`: model load 0.12 s, median 15.6 ms per prediction (min 14.8, max 25.7 ms).

MacBook Pro, Apple M5 Pro, macOS 27.2.1, Python 3.13.13, torch 2.14.1 (5 threads), same photo, current model: model load 0.10 s, **median 6.8 ms** per prediction (mean 6.8, min 6.7, max 7.4 ms). The first model, which has the same architecture, took a median of 9.2 ms on 14 December.

## iPhone app

`ios/` is an iPhone version of the same classifier. It shows the live camera, draws a frame around the objects it finds, and updates the predictions up to about eight times per second. The model runs on the phone with Core ML: no server, no internet, and no image leaves the device.

**Run it** (needs a Mac with Xcode and an iPhone with iOS 17 or newer):

1. Open `ios/SmartWaste.xcodeproj` in Xcode.
2. Select the SmartWaste target, *Signing & Capabilities*, and choose your team. A free Apple Account works; the app then has to be installed again after 7 days. If Xcode says the bundle identifier is taken, change it.
3. Connect the iPhone, select it at the top of the window and press Run (Cmd+R). The first time, iOS asks you to turn on Developer Mode and to trust the developer.
4. Tests: Product > Test (Cmd+U). They also run in the simulator, which has no camera but can classify a chosen photo.

**How it works:** camera frame → centre square (the area shown on screen) → Apple's Vision framework finds up to four foreground objects → a square cut-out around each object → resize to 224×224 → Core ML model → average over the last frames → frame and label on the picture, top 3 classes below. Without an object, the whole square is classified and no frame is drawn. A chosen photo is always classified as a whole.

- `scripts/export_coreml.py` converts `resnet18_v2.pth`. There is no retraining. Normalisation and softmax are inside the converted model, and the class names and image size are stored in it. The converted model is in the repository, so this script is only needed again if the weights change (`scripts/requirements-coreml.txt`, separate environment).
- `ImageResizer.swift` repeats Pillow's bilinear resize, because the iOS resizers give different pixels from the training notebook.
- Parity: the converted model matches the Colab notebook when it gets the same pixels (`tests/parity_images/*.png`, the JPEG photos as decoded by Pillow; largest difference 2.3e-08 on an iPhone 14 Pro Max, tolerance 0.001). iOS decodes JPEG files slightly differently from Pillow, so a chosen JPEG photo can differ more: up to 0.0002 on the phone and 0.0005 in the simulator, with the same top class. With the first model the difference reached 0.0113.
- Speed on the iPhone 14 Pro Max: mean 12 ms for resize + model (10 runs, same photo). A live frame takes a median of 84 ms with one object (including the second search) and 70 ms with three (20 runs on still pictures).
- The cut-out is 1.2 times the longer side of the object. On the 713 RealWaste validation photos this gives 88.4% accuracy and a wider one (1.9) 88.8%, but glass recall drops from 0.83 to 0.77. The tight one was chosen because in a cluttered room the wide cut-out around a tall bottle contained most of the scene, and the app called a plastic bottle "Cardboard".
- When Vision finds exactly one object, the app looks once more in the areas beside it, so that a less prominent second item also gets a frame. This was tuned on one phone picture.
- When the highest score is under 60%, the app names the two most likely materials, for example "Glass or Plastic?", and the frame turns grey. The 60% limit is an interface choice. It was not tuned on data, and wrong answers above it still happen.
- All 13 app tests pass on the phone. In the simulator 11 pass and the 2 box tests are skipped, because they need a real phone. Output in `results/m4_evidence/`.
- The live camera shows a running average so the label does not flicker. A chosen photo shows the raw model output.

**The boxes do not come from the trained model.** ResNet-18 only learned class names. The boxes come from Apple's `VNGenerateForegroundInstanceMaskRequest`, which was not trained in this project and finds any foreground object, not only waste. ResNet-18 then names each cut-out and always chooses one of the nine classes, even for something that is not waste. No detection accuracy has been measured. The simulator does not support the boxes.

## Limitations

- One label per photo: the model does not detect or separate several objects in one image. Only the iPhone app's live camera frames objects, using Apple's Vision framework.
- Trained on photos from one waste facility (RealWaste) and on single items with a white background (TrashNet). Home photos can look different from both.
- Glass and plastic are still confused at times. In one live try, a glass perfume bottle was called Plastic (55%). Miscellaneous Trash has the lowest F1 (0.80 on validation, 0.83 on test).
- The confidence is a softmax score, not a calibrated probability. Scores under 50% are flagged on the page (under 60% in the iPhone app).
- The test photos come from the same two sources as the training photos, so the test scores do not show how the model does in a new setting.
- It does not know local recycling rules.

## Roadmap

Milestone 4 (final submission, due 8 January 2027):

- [x] Evaluate the final model once on the held-out test set (714 images) and report accuracy, macro-F1 and the confusion matrix
- [x] Repeat training with several random seeds and report mean ± standard deviation
- [x] Ablation study: longer training, stronger augmentation, added TrashNet photos (four runs, one seed, validation data only)
- [ ] Error analysis of misclassified images
- [ ] Critical related-work review and comparison with published RealWaste results
- [ ] Final report in the IEEE conference template (at most 10 pages), with GitHub, Colab and video links under the author line
- [x] Mobile app: classify waste live from the phone camera, running the model on the device (code in `ios/`)
- [ ] 10–15 minute demo video (unlisted YouTube link)

## Credits and AI use

- ResNet-18 architecture and ImageNet weights: torchvision (BSD-3-Clause). RealWaste dataset: Single et al., 2023, UCI, CC BY 4.0.
- Unseen test photos: TrashNet (G. Thung and M. Yang, 2016), MIT licence.
- Flask upload handling follows the Flask documentation (file uploads pattern).
- Generative AI: ChatGPT helped with the Milestone 2 notebook, and Claude (Anthropic) helped write the Milestone 3 app structure, tests and this README, and the Milestone 4 notebooks (retraining, parity, final test), iPhone app and Core ML export. I reviewed, ran and tested the code myself; all reported results come from my own runs.
