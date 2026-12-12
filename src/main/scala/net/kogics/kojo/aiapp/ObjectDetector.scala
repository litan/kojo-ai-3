package net.kogics.kojo.aiapp

import java.awt.image.BufferedImage
import java.nio.file.Paths

import ai.djl.modality.cv.output.DetectedObjects
import ai.djl.modality.cv.Image
import ai.djl.repository.zoo.Criteria
import org.bytedeco.opencv.opencv_core.Mat

class ObjectDetector(modelDir: String, threshold: Double = 0.6) extends AutoCloseable {
  private var closed = false
  require(threshold >= 0 && threshold <= 1, "Detection threshold must be between 0 and 1")
  OfflineModels.enable()
  val (model, predictor) = {
    println("Loading 'object detection' model...")
    val translatorFactory = modelDir match {
      case s if s.contains("yolov5") => new ai.djl.modality.cv.translator.YoloV5TranslatorFactory()
      case s if s.contains("yolov8") => new ai.djl.modality.cv.translator.YoloV8TranslatorFactory()
      case _                         => throw new RuntimeException("Unknown object detection model")
    }

    import scala.jdk.CollectionConverters._
    val args: Map[String, AnyRef] = Map(
      "width" -> Int.box(640),
      "height" -> Int.box(640),
      "resize" -> Boolean.box(true),
      "rescale" -> Boolean.box(true),
      "optApplyRatio" -> Boolean.box(true),
      "threshold" -> Double.box(threshold),
    )

    val criteria =
      Criteria
        .builder()
        .setTypes(classOf[Image], classOf[DetectedObjects])
        .optModelPath(Paths.get(modelDir))
        .optTranslatorFactory(translatorFactory)
        .optArguments(args.asJava)
        .build()

    val mdl = criteria.loadModel()
    println("Done")
    try (mdl, mdl.newPredictor()) catch { case t: Throwable => mdl.close(); throw t }
  }

  def findObjects(imageMat: Mat): (DetectedObjects, BufferedImage) = {
    findObjects(matToBufferedImage(imageMat))
  }

  def findObjects(imagePath: String): (DetectedObjects, BufferedImage) =
    findObjects(ImageClassifier.readImage(Paths.get(imagePath)))

  /** Detect and annotate while preserving the caller's image. */
  def findObjects(image: BufferedImage): (DetectedObjects, BufferedImage) = synchronized {
    // DJL 0.30.0 copies non-ARGB images before drawing; only ARGB needs protection here.
    val detectionImage = if (image.getType == BufferedImage.TYPE_INT_ARGB) {
      new BufferedImage(image.getColorModel, image.copyData(null), image.isAlphaPremultiplied, null)
    }
    else image
    import ai.djl.pytorch.jni.JniUtils
    JniUtils.setGraphExecutorOptimize(false)
    val djlImage = bufferedImageToDjlImage(detectionImage)
    val detectedObjects = predictor.predict(djlImage)
    djlImage.drawBoundingBoxes(detectedObjects)
    (detectedObjects, djlImage.getWrappedImage.asInstanceOf[BufferedImage])
  }

  def countClasses(detections: DetectedObjects, watchClasses: Seq[String]): Map[String, Int] = {
    import scala.jdk.CollectionConverters._
    val names = detections.getClassNames.asScala
    watchClasses.map(name => name -> names.count(_ == name)).toMap
  }

  def close(): Unit = synchronized {
    if (!closed) { closed = true; try predictor.close() finally model.close() }
  }

}
