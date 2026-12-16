// Lab 01 (Grade 6): Fixed Rules vs. Learning from Examples
// #include /image-classifier.kojo

cleari()
clearOutput()

// --- TWEAK THESE SETTINGS ---
val useWebcam = false        // false = bundled photo cards, true = live webcam
val captureNewPhotos = true  // set false to reuse your last webcam capture!
val trainingRounds = 3       // Try: 3 vs. 1 (epochs)

val dataFolder =
    if (useWebcam) resolvedPath("photos/live_gestures_train")
    else resolvedPath("photos/gestures_train")

val testFolder = resolvedPath("photos/gestures_test")

if (useWebcam && captureNewPhotos) {
    ImageClassifierApp.clearData(dataFolder)
    ImageClassifierApp.captureWebcam(dataFolder, label = "fist", count = 20)
    ImageClassifierApp.captureWebcam(dataFolder, label = "vee", count = 20)
}

val msg = "Training model..."
val msgPic = Picture.text(msg, 50, cm.darkGrayClassic)
println(msg)
drawCentered(msgPic)

val model = ImageClassifier.train(
    dataDir = dataFolder,
    epochs = trainingRounds,
    seed = 42
)

println(f"Training Score:      ${model.trainAccuracy * 100}%.1f%%")
println(f"Practice-Test Score: ${model.valAccuracy * 100}%.1f%%")

msgPic.erase()

if (useWebcam) {
    ImageClassifierApp.testWebcam(model)
}
else {
    ImageClassifierApp.testFolderInteractive(model, testFolder)
}
