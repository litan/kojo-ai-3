// Lab 01 (Grade 6): Fixed Rules vs. Learning from Examples
// #include /image-classifier.kojo

cleari()
clearOutput()

// Set useWebcam = true if your PC has a webcam, or false for bundled photo cards
val useWebcam = true
val dataFolder =
    if (useWebcam) resolvedPath("photos/live_gestures_train")
    else resolvedPath("photos/gestures_train")

val testFolder = resolvedPath("photos/gestures_test")

if (useWebcam) {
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
    epochs = 3,
    seed = 42
)

println(f"Training Accuracy:   ${model.trainAccuracy * 100}%.1f%%")
println(f"Validation Accuracy: ${model.valAccuracy * 100}%.1f%%")

msgPic.erase()

if (useWebcam) {
    ImageClassifierApp.testWebcam(model)
}
else {
    ImageClassifierApp.testFolderInteractive(model, testFolder)
}
