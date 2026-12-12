package net.kogics.kojo

import java.nio.file.{Files, Paths}
import scala.util.Using
import aiapp.{ImageClassifier, ObjectDetector}

/** Optional native checks; arguments point to locally staged assets. No downloads. */
object CompanionNativeChecks {
  def main(args: Array[String]): Unit = {
    require(args.length >= 1, "Pass the local companion example directory")
    val root = Paths.get(args(0)).toAbsolutePath
    val (train, test) = nn.MnistOffline.load(root.resolve("models/mnist_data").toString, 64)
    try {
      assert(train.size() == 64 && test.size() == 10000)
      val manager = ai.djl.ndarray.NDManager.newBaseManager()
      try {
        val record = train.get(manager, 0)
        assert(record.getData.head.getShape.get(0) == 784)
        val values = record.getData.head.toFloatArray
        assert(values.forall(v => v >= 0 && v <= 1))
      } finally manager.close()
    } finally { train.close(); test.close() }
    val output = Files.createTempDirectory("kojo-image-roundtrip-")
    val model = ImageClassifier.train(root.resolve("photos/gestures_train").toString, epochs = 3,
      backboneDir = root.resolve("models/resnet18_embedding").toString)
    val imagePath = root.resolve("photos/gestures_test/fist/01.jpg")
    val image = javax.imageio.ImageIO.read(imagePath.toFile)
    val before = try {
      println(s"Image accuracy train=${model.trainAccuracy} val=${model.valAccuracy}")
      assert(model.trainAccuracy >= 0.9 && model.valAccuracy >= 0.9, "Gesture classification should learn both classes")
      val predictions = model.predict(image)
      assert(predictions.head._1 == "fist", s"Unexpected gesture prediction: $predictions")
      assert(math.abs(predictions.map(_._2).sum - 1) < 1e-6)
      // Simulate UI/webcam threads where PyTorch's thread-local gradMode defaults to true.
      var workerError: Throwable = null
      var workerPredictions: Seq[(String, Double)] = Seq.empty
      val worker = new Thread(() => {
        try workerPredictions = model.predict(image)
        catch { case t: Throwable => workerError = t }
      })
      worker.start(); worker.join()
      if (workerError != null) throw workerError
      assert(workerPredictions.map(_._1) == predictions.map(_._1))
      predictions.zip(workerPredictions).foreach { case (a, b) => assert(math.abs(a._2 - b._2) < 1e-6) }
      model.save(output.toString)
      predictions
    } finally model.close()
    model.close() // Closing twice must remain safe.
    try { model.predict(image); assert(false, "Closed classifier should reject predictions") }
    catch { case _: IllegalArgumentException => () }
    assert(Files.isRegularFile(output.resolve("image-classifier-0000.params")))
    Using.resource(ImageClassifier.load(output.toString)) { loaded =>
      assert(loaded.classes == model.classes)
      assert(loaded.trainAccuracy == model.trainAccuracy && loaded.valAccuracy == model.valAccuracy)
      val after = loaded.predict(image)
      assert(before.map(_._1) == after.map(_._1))
      before.zip(after).foreach { case (a, b) => assert(math.abs(a._2 - b._2) < 1e-6) }
      // Re-saving over an existing directory should clear higher-numbered checkpoints.
      Files.write(output.resolve("image-classifier-0005.params"), "stale".getBytes(java.nio.charset.StandardCharsets.UTF_8))
      loaded.save(output.toString)
    }
    assert(!Files.exists(output.resolve("image-classifier-0005.params")))
    assert(Files.isRegularFile(output.resolve("image-classifier-0000.params")))
    Using.resource(ImageClassifier.load(output.toString)) { reloaded =>
      assert(reloaded.classes == model.classes)
      val afterResave = reloaded.predict(image)
      assert(before.map(_._1) == afterResave.map(_._1))
      before.zip(afterResave).foreach { case (a, b) => assert(math.abs(a._2 - b._2) < 1e-6) }
    }
    val detector = new ObjectDetector(root.resolve("models/yolov8n").toString)
    try {
      val (objects, marked) = detector.findObjects(image)
      assert(marked.getWidth == image.getWidth)
      val counts = detector.countClasses(objects, Seq("person", "bottle"))
      assert(counts.keySet == Set("person", "bottle"))
    } finally detector.close()
    val faceDetector = new aiapp.FaceDetector(root.resolve("models/face_detection_model").toString)
    try {
      val mat = org.bytedeco.javacv.Java2DFrameUtils.toMat(image)
      try {
        val faces = faceDetector.locateFaces(mat)
        faces.foreach(_.close())
        val embedder = new aiapp.FaceEmbedder(root.resolve("models/face_feature_model").toString)
        try {
          val rect = new org.bytedeco.opencv.opencv_core.Rect(0, 0, image.getWidth, image.getHeight)
          try {
            val resized = embedder.extractAndResizeFace(mat, rect)
            try {
              val embedding = embedder.faceEmbedding(resized)
              assert(embedding.nonEmpty && embedding.forall(java.lang.Float.isFinite))
            } finally resized.close()
          } finally rect.close()
        } finally embedder.close()
      } finally mat.close()
    } finally faceDetector.close()
    println("Companion native checks passed")
  }
}
