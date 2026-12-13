// Lab 11 (Grade 8): Applied Vision Capstone — Build & Audit a Smart AI System
// #include /image-classifier.kojo
// #include /object-detection.kojo

cleari()
clearOutput()

// --- CHOOSE YOUR CAPSTONE TRACK: "A" (Custom ResNet-18) or "B" (Smart YOLOv8) ---
val track     = "A"
val useWebcam = false // true = live webcam, false = bundled photo folders

if (track == "A") {
    // Track A: Offline ResNet-18 Classifier (Waste Sorting / Hand Signs / Leaves)
    val trainDir = resolvedPath("photos/gestures_train") // Or your labeled photos/waste_train
    val auditDir = resolvedPath("photos/gestures_test") // Test dim light & new objects!

    val clf = ImageClassifier.train(dataDir = trainDir, epochs = 4, seed = 42)
    println(f"Train Accuracy: ${clf.trainAccuracy * 100}%.1f%%")
    println(f"Val   Accuracy: ${clf.valAccuracy * 100}%.1f%%")

    clf.save(resolvedPath("models/my_image_model"))
    if (useWebcam) ImageClassifierApp.testWebcam(clf) else try clf.auditFolder(auditDir) finally clf.close()
} else {
    // Track B: YOLOv8 Smart Traffic / Safety Counter + CSV Log
    val detector = new ObjectDetector(resolvedPath("models/yolov8n"), threshold = 0.60)
    detector.runCounterAndLog(
        photoDir = resolvedPath("photos/street_classroom"),
        watchClasses = Seq("person", "bicycle", "car", "bottle"),
        outCsv = resolvedPath("build/detections_log.csv"),
        useWebcam = useWebcam
    )
}
