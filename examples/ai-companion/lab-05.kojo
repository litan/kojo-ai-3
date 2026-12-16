// Lab 05 (Grade 6): See -> Decide -> Alert (Smart Object Detector)
// #include /object-detection.kojo

cleari()
clearOutput()

// --- TWEAK THESE TWO SETTINGS ---
val targetObject = "person"     // Try: "bicycle", "bottle", "chair", "cell phone"
val confidenceThreshold = 0.60  // Try: 0.30 (sensitive) vs. 0.85 (strict)
val useWebcam = false           // true = live webcam, false = bundled photo pack

val detector = new ObjectDetector(
    modelDir = resolvedPath("models/yolov8n"),
    threshold = confidenceThreshold
)

if (useWebcam) {
    detector.runWebcamAlert(alertOn = targetObject)
} else {
    detector.runPhotoAlert(
        photoDir = resolvedPath("photos/street_classroom"),
        alertOn = targetObject
    )
}
