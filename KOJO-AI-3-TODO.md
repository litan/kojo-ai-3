# kojo-ai-3 AI Companion Booklet TODO

Goal: support all 14 Grades 6–8 booklet labs offline, on CPU, with optional webcams.

Repository: `/home/lalit/t1/work/kojo-ai-3`. The existing working build uses version 0.9.0, Scala 2.13.18, DJL 0.30.0, and PyTorch 2.4.0 CPU.

Publishing, release archive assembly, manual distribution builds, and installer creation are deferred to the maintainer. No new runtime or test-framework dependencies are introduced.

References: `/home/lalit/t1/work/kojo-workshop-lm/ct-ai/ai-companion/` for the booklet contract, scripts, CSVs, reference metrics, teacher guide, and verification checklist; `/home/lalit/work/ai_fundamentals` for reference implementations.

## Phase 1 — Data helpers

- [x] Add dropMissing, typed exact dropDuplicates preserving first-occurrence order/schema, inclusive numeric filterRange, and classCounts.
- [x] Add seeded Fisher–Yates trainTestSplit and rmseOf.
- [x] Guard StandardScaler against constant columns.

## Phase 2 — Classical ML

- [x] Add closed-form LinearRegression with slope, intercept, RMSE, prediction, and fit charts.
- [x] Add seeded K-Means++ with sorted centroids, remapped labels, and cluster charts.
- [x] Add KNN with training-only population-standard-deviation scaling, constant-feature handling, stable neighbor ordering, alphabetical vote ties, accuracy/confusion/group reports.
- [x] Add ml.kojo chart wrappers, preserving compiled Scala / Kojo GUI separation.
- [x] Store all eight CSV fixtures and the original Python metrics in this repository.
- [x] Add dependency-free JVM checks and record JVM metrics separately from Python results.

## Phase 3 — Photo and webcam vision

- [x] Add ObjectDetector threshold and BufferedImage/path overloads, class counts, and CSV output.
- [x] Add photo alert, webcam alert, photo counter/gallery, and webcam counter wrappers.
- [x] Add static-photo face verification, normalized cosine similarity, pairs manifest parsing, and confusion totals with explicit skipped-pair reporting.
- [x] Resolve model paths in resource facades and pass explicit paths to compiled code.
- [x] Add Close/Stop controls and model/camera cleanup; expose webcam callback errors rather than silently swallowing them.

## Phase 4 — Offline image classifier

- [x] Load a local frozen ResNet-18 backbone and train a small softmax head on CPU.
- [x] Add seeded per-class 80/20 splitting, accuracy reporting, prediction, folder auditing, and cleanup.
- [x] Save/load class order, preprocessing/feature scaling, head parameters, and a copy of the backbone.
- [x] Add webcam capture/testing and interactive photo-folder testing.
- [x] Verify native offline loading and save/close/load/predict agreement without depending on the original training directory.

## Phase 5 — Netlib, MNIST, and game

- [x] Add offline MNIST IDX loading, plain/gzip support, subset limits, and closeable datasets.
- [x] Promote NeuralNet with visualization and absolute/relative model paths.
- [x] Promote ClassificationNet with function listeners, numeric testAccuracy, and save(path).
- [x] Promote DigitReader with probability bars, optional enlarged pixel-value grid, and cleanup.
- [x] Fix Lab 10 at exactly two hidden layers: default Seq(38, 12), smaller trial Seq(16, 8). Validate both widths are positive.
- [x] Keep the compatible six-tensor digit model format; verify both architectures train, save, reload, and agree on predictions.
- [x] Promote CarDodgeGame rule/nn modes with a supplied model path and cleanup.

## Phase 5B — Pure-Scala Grade 6 Interactive Playgrounds (Labs 02 & 03)

- [x] Add `net.kogics.kojo.ml.ClusterPlayground` and `/cluster-playground.kojo` (`ClusterPlaygroundApp.run(k, preset, seed)`) with `"mystery-leaves"`, `"rings"`, and `"blank"` presets, step/run/reseed/addPoint/reset controls, and `Group 1..k` HUD.
- [x] Add `net.kogics.kojo.ml.GridWorldRL` and `/rl-playground.kojo` (`GridWorldRLApp.run(mapName, episodes, trapPenalty, exploreChance, seed)`) with `"treasure"`, `"bridge"`, and `"detour"` 5×5 maps, tabular Q-learning (`alpha = 0.2, gamma = 0.9`), animated episode/greedy playback, live RL HUD, and click-to-toggle Wall/Trap/Open without retraining.
- [x] Add ScalaTest suites `ClusterPlaygroundSpec` and `GridWorldRLSpec`.

## Phase 6 — Examples, assets, and verification

- [x] Sync all 14 starter scripts (`lab-01.kojo` – `lab-14.kojo`) directly under `examples/ai-companion` beside `data/models/photos/styles` (keeping `ImageClassifierApp.testWebcam(clf)` in Lab 13).
- [x] Update booklet compile-check and companion verification scripts/docs for 14 labs.
- [ ] Live-test new `lab-02.kojo` (`ClusterPlaygroundApp`), `lab-03.kojo` (`GridWorldRLApp`), and updated `lab-01.kojo` (`useWebcam = false` default, `captureNewPhotos`, `trainingRounds`) in Kojo.
- [x] Add a local-only asset preparation script. Stage existing models, MNIST data, gesture train/test photos, sample scenes, styles, and Rangoli image locally; ignore staged assets in Git.
- [x] Make Lab 11 Track A runnable with the available gesture collection; document switching to labeled waste photographs.
- [x] Add reproducible compile checks against the real Kojo API and native/model checks without release packaging.
- [x] Record irrigation k=5 JVM metrics: 91.7% train / 91.7% test, confusion No=(5,1), Yes=(0,6), after cleaning 75 to 60 rows and splitting 48/12.
- [ ] Supply consenting/self-shot or synthetic face pairs plus pairs.csv for optional Lab 08 Part B.
- [ ] Supply a separately labeled waste collection when using the waste-sorting capstone.
- [ ] Replace generic sample scenes with the desired Indian classroom/street photographs and complete final asset attribution/redistribution review.
- [x] Record maintainer confirmation that all 12 samples worked live in Kojo after the DigitReader redraw fix.
- [ ] Retest the subsequent webcam frame-swap changes live.
- [ ] Run the complete live Kojo canvas, Prev/Next, pixel-grid, webcam, style-transfer, and gameplay checklist on classroom hardware with networking disconnected.
- [ ] Measure training time on target hardware; do not publish unmeasured timing claims.
- [x] Reconcile upstream booklet scripts/API contract with the repository examples: root-level lab layout, two hidden layers, image preprocessing/split behavior, dataset cleanup, and gesture capstone default.
- [x] Update upstream teacher-guide.typ, VERIFY_AND_CAPTURE.md, and the Lab 09 figure generator to the JVM results.
- [x] Regenerate figures and rebuild the 37-page booklet PDF after the implementation review; Typst completed without warnings.
- [ ] Mark the booklet Verified & Print-Ready only after live checks pass. Screenshot replacement remains optional.

See examples/ai-companion/README.md for paths, API behavior, asset preparation, exact metrics, and check commands. The sibling kojo-workshop-lm booklet sources, figures, and PDF have been synchronized and rebuilt after the implementation review.

## Future

Reinforcement-learning integration from kojo-rl-server remains outside this release.

## Implementation review follow-up

- [x] Normalize FaceVerifier scores to [0, 1], validate inputs/thresholds, and add endpoint/invalid-input tests.
- [x] Decode NeuralNet parameters to explicit EOF boundaries without changing the file format; test >8 KB round trips and truncated tensors.
- [x] Close classification gradient collectors in a nested scope before updates; remove the duplicate import and test updates/exception cleanup.
- [x] Replace webcam frames by drawing the fresh group before erasing the previous group, with per-session display cleanup.
- [x] Target the current Kojo checkout and verify matching Scala 2.13.18 JARs using its exported dependency classpath.
- [x] Align Lab 01 on fist/vee, fix displayed starter paths, and preserve the two-hidden-layer Lab 10 design.
- Skill file intentionally retained at the maintainer's request; do not delete it.
- [x] Rebuild and inspect affected PDF pages; verify all 24 CSV copies remain unchanged and all eight datasets match.
