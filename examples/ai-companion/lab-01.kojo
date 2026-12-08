// Lab 01 (Grade 6): Fixed Rules vs. Learning from Examples
// #include /image-classifier.kojo

cleari()
clearOutput()

// Set useWebcam = true if your PC has a webcam, or false for bundled photo cards
val useWebcam = false
val dataFolder = resolvedPath("photos/gestures_train")
val testFolder = resolvedPath("photos/gestures_test")

// Optional: capture your own 2 classes via webcam before training
// ImageClassifier.captureWebcam(dataFolder, label = "fist", count = 20)
// ImageClassifier.captureWebcam(dataFolder, label = "vee", count = 20)

val model = ImageClassifier.train(
    dataDir = dataFolder,
    epochs = 3,
    seed = 42
)

println(f"Training Accuracy:   ${model.trainAccuracy * 100}%.1f%%")
println(f"Validation Accuracy: ${model.valAccuracy * 100}%.1f%%")

if (useWebcam) {
    model.testWebcam()
} else {
    model.testFolderInteractive(testFolder)
}
