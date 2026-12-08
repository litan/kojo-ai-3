import net.kogics.kojo.aiapp.FaceDetector
import net.kogics.kojo.aiapp.FaceEmbedder

object FaceVerifier {
    def comparePhotoPairs(photoDir: String, threshold: Float = 0.90f): Unit =
        net.kogics.kojo.aiapp.FaceVerifier.comparePhotoPairs(resolvedPath(photoDir), threshold,
            resolvedPath("models/face_detection_model"), resolvedPath("models/face_feature_model"))
}
