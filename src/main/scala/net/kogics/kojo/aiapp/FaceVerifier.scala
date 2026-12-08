package net.kogics.kojo.aiapp

import java.nio.file.Paths
import org.bytedeco.javacv.Java2DFrameUtils
import tech.tablesaw.api.Table

object FaceVerifier {
  /** Cosine mapped to [0, 1], matching the original FaceID demo and booklet thresholds. */
  def cosineSimilarity(a: Array[Float], b: Array[Float]): Float = {
    require(a.nonEmpty && a.length == b.length, "Embeddings must have matching nonzero lengths")
    require(a.forall(java.lang.Float.isFinite) && b.forall(java.lang.Float.isFinite), "Embeddings must be finite")
    val normA = math.sqrt(a.map(x => x.toDouble * x).sum)
    val normB = math.sqrt(b.map(x => x.toDouble * x).sum)
    require(normA > 0 && normB > 0, "Cannot compare zero embeddings")
    val cosine = a.indices.map(i => a(i).toDouble * b(i)).sum / (normA * normB)
    ((math.max(-1.0, math.min(1.0, cosine)) + 1.0) / 2.0).toFloat
  }
  def comparePhotoPairs(photoDir: String, threshold: Float, detectorDir: String, embedderDir: String): Unit = {
    require(threshold >= 0 && threshold <= 1, "Normalized cosine threshold must be between 0 and 1")
    val root = Paths.get(photoDir)
    val pairs = Table.read().csv(root.resolve("pairs.csv").toFile)
    val detector = new FaceDetector(detectorDir)
    try {
      val embedder = new FaceEmbedder(embedderDir)
      try {
        def embedding(name: String): Array[Float] = {
          val image = Java2DFrameUtils.toMat(ImageClassifier.readImage(root.resolve(name)))
          try {
            val rects = detector.locateFaces(image)
            try {
              require(rects.size == 1, s"$name: expected one face; found ${rects.size}")
              val face = embedder.extractAndResizeFace(image, rects.head)
              try embedder.faceEmbedding(face) finally face.close()
            } finally rects.foreach(_.close())
          } finally image.close()
        }
        var tp = 0; var fp = 0; var tn = 0; var fn = 0; var skipped = 0
        for (i <- 0 until pairs.rowCount()) {
          val a = pairs.stringColumn("ImgA").get(i); val b = pairs.stringColumn("ImgB").get(i)
          try {
            val score = cosineSimilarity(embedding(a), embedding(b))
            val actual = pairs.column("SamePerson").getString(i).trim.toLowerCase match {
              case "true" | "1" | "yes" => true
              case "false" | "0" | "no" => false
              case other => throw new IllegalArgumentException(s"Invalid SamePerson: $other")
            }
            val predicted = score >= threshold
            if (actual && predicted) tp += 1 else if (predicted) fp += 1 else if (actual) fn += 1 else tn += 1
            println(f"$a / $b: similarity=$score%.4f match=$predicted condition=${pairs.stringColumn("Condition").get(i)}")
          } catch { case scala.util.control.NonFatal(e) => skipped += 1; println(s"Skipped $a / $b: ${e.getMessage}") }
        }
        println(s"TP=$tp FP=$fp TN=$tn FN=$fn Skipped=$skipped")
      } finally embedder.close()
    } finally detector.close()
  }
}
