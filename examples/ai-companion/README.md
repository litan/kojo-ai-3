# AI Companion Booklet examples

Open `lab-01.kojo` through `lab-14.kojo` directly from this directory after installing the updated Kojo AI extension. Keep `data/`, `models/`, `photos/`, and `styles/` beside these scripts. Kojo resolves relative paths against its last load/store directory; reopen a lab from this directory if you have opened another file elsewhere.

All eight CSVs are included. Models and photographs are staged locally and ignored by Git.

To build a clean, self-contained `ai-companion/` bundle directory (and optional `.zip` for a pen drive or cloud folder) using the pinned public datasets in `scripts/companion-manifest.json`:

```sh
python3 scripts/build-companion-bundle.py \
  --out target/ai-companion-bundle \
  --clean \
  --cache-dir ~/.cache/kojo-ai-companion \
  --gzip-mnist \
  --zip target/ai-companion.zip
```

By default this reuses the seven pretrained models already staged under `examples/ai-companion/models` (excluding runtime outputs like `my_image_model/` or `live_gestures_train/`), or you can pass `--models-dir` or `--reference-root` + `--djl-cache` to copy them from elsewhere. Downloaded upstream archives are verified by SHA-256 and kept in `--cache-dir`; pass `--offline` to rebuild purely from cache without network access. To refresh only the public photo folders inside `examples/ai-companion`, run with `--out examples/ai-companion --only-photos`.

To stage purely local assets without downloading anything (including the original local gesture fallback):

```sh
python3 scripts/prepare-companion-assets.py \
  --reference-root /path/to/ai_fundamentals \
  --djl-cache /path/to/.djl.ai/cache \
  --booklet-root /path/to/kojo-workshop-lm/ct-ai/ai-companion
```

Run either command from the repository root. The booklet-root argument is optional; without it, provide your own `photos/my_rangoli.png`.

The staged layout is:

```text
ai-companion/
  lab-01.kojo ... lab-14.kojo
  data/                         # Eight CSVs
  models/
    mnist.djl.model
    mnist_data/                 # Four IDX files, plain or .gz
    resnet18_embedding/         # resnet18_embedding.pt and serving.properties
    yolov8n/
    nst_model_pt/
    face_detection_model/
    face_feature_model/
  photos/
    gestures_train/{fist,vee}/
    gestures_test/{fist,vee}/
    street_classroom/           # Existing sample scenes for a smoke test
    my_rangoli.png
  styles/
  build/                        # Created on demand for output
```

Lab 13 Track A defaults to the staged gesture collection. For a waste-sorting project, supply labeled `photos/waste_train/<class>/` and `photos/waste_audit/<class>/` directories and change the two paths in the script. Choose genuinely different conditions/objects for an audit; adjacent webcam frames are a basic demonstration, not an independent generalization benchmark.

Lab 10 Part B is optional. Supply consenting/self-shot or synthetic face photographs in `photos/face_pairs/` and a `pairs.csv` manifest:

```csv
ImgA,ImgB,SamePerson,Condition
person-a-light.jpg,person-a-dim.jpg,true,dim light
person-a-light.jpg,person-b-light.jpg,false,different people
```

Each image must contain exactly one detectable face. Unusable pairs are reported as skipped and excluded from the confusion totals. The locally staged scene photographs are existing style-transfer samples, not a newly curated Indian classroom/street collection. Face pairs and a waste collection are not supplied by the preparation script.

## Model and API behavior

- `/ml.kojo` includes dataframe/chart support and supplies regression, KNN, KMeans, splitting, and RMSE helpers.
- `/cluster-playground.kojo` supplies `ClusterPlaygroundApp.run(k, preset, seed)` (Lab 02 — interactive 2D K-Means over `"mystery-leaves"`, `"rings"`, and `"blank"`, backed by `net.kogics.kojo.ml.ClusterPlayground`).
- `/rl-playground.kojo` supplies `GridWorldRLApp.run(mapName, episodes, puddlePenalty, wallPenalty, exploreChance, seed)` (Lab 03 — interactive 5×5 tabular Q-learning over `"treasure"`, `"bridge"`, and `"detour"`, backed by `net.kogics.kojo.ml.GridWorldRL`).
- `/netlib.kojo` supplies NeuralNet, ClassificationNet, offline MNIST, DigitReaderApp, and CarDodgeGame.
- Lab 12 uses exactly two hidden layers, default `Seq(38, 12)` or smaller trial `Seq(16, 8)`. Changing widths preserves DigitReader compatibility; changing the number of hidden layers is outside this booklet example.
- `MnistOffline.load` returns two closeable datasets. Keep them alive while training/evaluating, then close both; Lab 12 demonstrates this with `ndScoped`.
- `/image-classifier.kojo` resolves the local backbone path before calling compiled code. It extracts frozen ResNet-18 features and trains a small softmax head on CPU. Each class is split 80/20, retaining at least one image in each split. `seed` controls the split and head-training order.
- Image training and prediction both resize RGB images to 224×224, convert to tensors, and apply ImageNet normalization. Training statistics for feature scaling are saved with the head.
- `save(modelDir)` copies the backbone and saves the head, class order, scaling, and accuracy metadata. `load(modelDir)` needs neither the original training directory nor the original backbone directory. Keep the saved directory intact.
- Close compiled models after noninteractive use. Interactive displays provide Close/Stop controls and register animation-stop cleanup. Webcam capture closes after the requested number of photos; its Start control begins saving.
- `runCounterAndLog` writes one count row per photo, then opens a gallery. Webcam mode writes one row per processed frame until stopped. CSV parent directories are created automatically; a run replaces the specified CSV.
- Face verification reports `(cosine + 1) / 2` scores in `[0, 1]`, matching the original FaceID demo and the booklet thresholds.
- Booklet model helpers enable DJL offline mode for the process. Missing models/native libraries fail locally rather than triggering downloads.

## Verified JVM results

The reference CSVs and original Python metrics are also stored under `src/test/resources/companion/`. JVM checks confirm the regression, garden-leaf predictions, 97.2% clustering purity, sports subgroup dataset results, and irrigation cleaning from 75 to 60 rows.

With Fisher–Yates, `java.util.Random(42)`, and a 48/12 irrigation split, `k=5` gives **91.7% training accuracy and 91.7% test accuracy**. The test confusion table is:

| Actual / Predicted | No | Yes |
| --- | ---: | ---: |
| No | 5 | 1 |
| Yes | 0 | 6 |

These replace the Python reference's 97.9% / 83.3% for this JVM implementation. The sibling booklet source teacher guide, verification checklist, and figure generators have been synchronized. The implementation-review follow-up regenerates the booklet figures and PDF.

## Checks without release packaging

Run the everyday ScalaTest suites with `sbt test`, or select a suite with
`sbt 'testOnly *KNNClassifierSpec'`. These tests use bundled CSV fixtures and do
not require model assets. The model-backed runner is separate and opt-in:

```sh
sbt 'Test / runMain net.kogics.kojo.CompanionNativeChecks examples/ai-companion'
```

For checks without sbt, use the existing dependency JAR directory and local Scala
installation. Run `sbt test` once beforehand to resolve ScalaTest and export its
test dependency classpath. The script reuses that local export without downloads;
`--test-classpath` can instead supply an explicit classpath containing ScalaTest
and its dependencies.

```sh
python3 scripts/check-companion.py \
  --scala-home /path/to/scala-2.13.18 \
  --java /path/to/jdk17/bin/java \
  --dependency-dir dist \
  --kojo-project /path/to/current/kojo-checkout \
  --native
```

Omit `--native` to skip model-backed checks. Omit `--kojo-project` to run only compiled Scala/data checks. The checkout must already be compiled with sbt and have its runtime dependency classpath export. The runner reads that export and rejects Scala library/compiler/reflect versions that differ from `--scala-home`; the current target is Scala 2.13.18. `--kojo-classpath` remains an explicit override with the same version check.

Automated checks cover Scala compilation, all 14 scripts against the real Kojo API, tabular results, offline model loading, image-model save/reload prediction agreement, and both two-hidden-layer MNIST architectures. They do not replace live canvas/webcam/gameplay checks. Measure classroom training time on the actual target CPU.

## Sources

The starter scripts and CSVs were copied from the companion booklet workspace at `kojo-workshop-lm/ct-ai/ai-companion`. Neural-network resources were adapted from this project's referenced `ai_fundamentals/netlib` scripts. Gesture photographs and pretrained model assets are copied from that local reference checkout and DJL cache. Style/sample-photo sources are documented in the repository's main README. Preserve attribution and verify redistribution permissions for the final manually assembled asset collection.

## Live verification status

The maintainer confirmed that the original 12 samples worked in live Kojo after the DigitReader redraw fix. Live verification of the new Labs 02 & 03 playgrounds (`ClusterPlaygroundApp`, `GridWorldRLApp`), updated Lab 01 defaults, optional webcam/face-pair branches, offline classroom conditions, and CPU timing measurements remains pending.
