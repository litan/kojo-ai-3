package net.kogics.kojo.aiapp

import java.awt.image.BufferedImage
import java.io.{DataInputStream, DataOutputStream}
import java.nio.file.{Files, Path, Paths, StandardCopyOption}
import javax.imageio.ImageIO
import scala.jdk.CollectionConverters._
import scala.util.Using
import ai.djl.modality.cv.Image
import ai.djl.modality.cv.transform.{Normalize, Resize, ToTensor}
import ai.djl.ndarray.NDList
import ai.djl.repository.zoo.{Criteria, ZooModel}
import ai.djl.translate.{Batchifier, Pipeline, Translator, TranslatorContext}

/** Frozen local ResNet-18 features followed by a trainable softmax head. */
final class ImageClassifier private (val classes: Vector[String], backboneDir: Path,
    private val weights: Array[Array[Double]], private val means: Array[Double], private val scales: Array[Double],
    val trainAccuracy: Double, val valAccuracy: Double) extends AutoCloseable {
  private val backbone = ImageClassifier.openBackbone(backboneDir)
  private val predictor = try backbone.newPredictor() catch { case t: Throwable => backbone.close(); throw t }
  private var closed = false
  def predict(img: BufferedImage): Seq[(String, Double)] = synchronized {
    require(!closed, "Image classifier is closed")
    val features = predictor.predict(bufferedImageToDjlImage(img)).map(_.toDouble)
    val probabilities = ImageClassifier.probabilities(features, weights, means, scales)
    classes.zip(probabilities.toSeq).sortBy { case (name, probability) => (-probability, name) }
  }
  def auditFolder(auditDir: String): Unit = {
    val files = ImageClassifier.labeledImages(Paths.get(auditDir))
    require(files.nonEmpty, s"No labeled audit images in $auditDir")
    var correct = 0
    files.foreach { case (path, actual) =>
      val (predicted, confidence) = predict(ImageClassifier.readImage(path)).head
      if (actual == predicted) correct += 1
      println(f"${path.getFileName}: expected=$actual predicted=$predicted confidence=$confidence%.3f")
    }
    println(f"Audit Accuracy: ${correct * 100.0 / files.size}%.1f%% (n=${files.size})")
  }
  def save(modelDir: String): Unit = synchronized {
    require(!closed, "Image classifier is closed")
    val target = Paths.get(modelDir).toAbsolutePath.normalize()
    require(!target.startsWith(backboneDir.toAbsolutePath.normalize()), "Save outside the source backbone directory")
    Files.createDirectories(target)
    val localBackbone = target.resolve("backbone")
    if (localBackbone != backboneDir.toAbsolutePath.normalize()) {
      Using.resource(Files.walk(backboneDir)) { stream =>
        stream.iterator().asScala.foreach { source =>
          val dest = localBackbone.resolve(backboneDir.relativize(source))
          if (Files.isDirectory(source)) Files.createDirectories(dest)
          else Files.copy(source, dest, StandardCopyOption.REPLACE_EXISTING)
        }
      }
    }
    Using.resource(new DataOutputStream(Files.newOutputStream(target.resolve("classifier.bin")))) { out =>
      out.writeUTF("KOJO-IMAGE-1") // Includes fixed RGB resize/normalization contract.
      out.writeInt(classes.size); classes.foreach(out.writeUTF)
      out.writeInt(means.length)
      means.foreach(out.writeDouble); scales.foreach(out.writeDouble)
      weights.foreach(_.foreach(out.writeDouble))
      out.writeDouble(trainAccuracy); out.writeDouble(valAccuracy)
    }
  }
  def close(): Unit = synchronized {
    if (!closed) { closed = true; try predictor.close() finally backbone.close() }
  }
}
object ImageClassifier {
  private class EmbeddingTranslator extends Translator[Image, Array[Float]] {
    def processInput(ctx: TranslatorContext, image: Image): NDList = {
      val pipeline = new Pipeline().add(new Resize(224, 224)).add(new ToTensor())
        .add(new Normalize(Array(0.485f, 0.456f, 0.406f), Array(0.229f, 0.224f, 0.225f)))
      pipeline.transform(new NDList(image.toNDArray(ctx.getNDManager)))
    }
    def processOutput(ctx: TranslatorContext, output: NDList): Array[Float] = output.singletonOrThrow().toFloatArray
    override def getBatchifier: Batchifier = Batchifier.STACK
  }
  private def openBackbone(dir: Path): ZooModel[Image, Array[Float]] = {
    OfflineModels.enable()
    require(Files.isDirectory(dir), s"Missing offline ResNet-18 embedding directory: $dir")
    Criteria.builder().setTypes(classOf[Image], classOf[Array[Float]]).optEngine("PyTorch")
      .optModelPath(dir).optModelName("resnet18_embedding").optTranslator(new EmbeddingTranslator()).build().loadModel()
  }
  private[aiapp] def readImage(path: Path): BufferedImage = {
    val image = ImageIO.read(path.toFile)
    require(image != null, s"Unreadable image: $path")
    image
  }
  private[aiapp] def imageFiles(dir: Path): Vector[Path] = {
    OfflineModels.enable()
    require(Files.isDirectory(dir), s"Missing photo directory: $dir")
    Using.resource(Files.list(dir)) { stream =>
      stream.iterator().asScala.filter(p => Files.isRegularFile(p) && p.toString.toLowerCase.matches(".*\\.(jpg|jpeg|png|bmp)"))
        .toVector.sortBy(_.getFileName.toString)
    }
  }
  private def labeledImages(root: Path): Vector[(Path, String)] = {
    require(Files.isDirectory(root), s"Missing labeled image directory: $root")
    Using.resource(Files.list(root)) { stream =>
      stream.iterator().asScala.filter(Files.isDirectory(_)).toVector.sortBy(_.getFileName.toString)
        .flatMap(dir => imageFiles(dir).map(_ -> dir.getFileName.toString))
    }
  }
  private def probabilities(x: Array[Double], weights: Array[Array[Double]], means: Array[Double], scales: Array[Double]): Array[Double] = {
    require(x.length == means.length, "Backbone embedding dimensions do not match saved classifier")
    val scores = weights.map(w => w.last + x.indices.map(j => w(j) * (x(j) - means(j)) / scales(j)).sum)
    val maximum = scores.max
    val exp = scores.map(s => math.exp(s - maximum)); val total = exp.sum
    exp.map(_ / total)
  }
  def train(dataDir: String, epochs: Int = 3, seed: Long = 42, backboneDir: String): ImageClassifier = {
    require(epochs > 0, "epochs must be positive")
    val files = labeledImages(Paths.get(dataDir))
    val classes = files.map(_._2).distinct.sorted
    require(classes.size >= 2 && classes.forall(c => files.count(_._2 == c) >= 2), "Provide at least two images for each of at least two classes")
    val rng = new scala.util.Random(seed)
    val backbonePath = Paths.get(backboneDir).toAbsolutePath.normalize()
    val embedded = Using.resource(openBackbone(backbonePath)) { model =>
      Using.resource(model.newPredictor()) { predictor =>
        files.map { case (path, label) =>
          (predictor.predict(bufferedImageToDjlImage(readImage(path))).map(_.toDouble), classes.indexOf(label))
        }
      }
    }
    // Split within each class so tiny classroom datasets retain every label.
    val splits = classes.indices.map { c =>
      val shuffled = rng.shuffle(embedded.filter(_._2 == c))
      shuffled.splitAt(math.max(1, math.min(shuffled.size - 1, (shuffled.size * 0.8).toInt)))
    }
    val training = splits.flatMap(_._1); val validation = splits.flatMap(_._2)
    val dims = training.head._1.length
    val means = Array.tabulate(dims)(j => training.map(_._1(j)).sum / training.size)
    val scales = Array.tabulate(dims)(j => math.max(1e-6, math.sqrt(training.map(r => math.pow(r._1(j) - means(j), 2)).sum / training.size)))
    val weights = Array.fill(classes.size, dims + 1)(0.0)
    for (_ <- 0 until epochs; (x, label) <- rng.shuffle(training)) {
      val probs = probabilities(x, weights, means, scales)
      for (c <- classes.indices) {
        val gradient = probs(c) - (if (label == c) 1.0 else 0.0)
        for (j <- x.indices) weights(c)(j) -= 0.01 * gradient * (x(j) - means(j)) / scales(j)
        weights(c)(dims) -= 0.01 * gradient
      }
    }
    def accuracy(rows: Seq[(Array[Double], Int)]): Double = rows.count { case (x, label) =>
      val probs = probabilities(x, weights, means, scales)
      probs.indices.maxBy(probs) == label
    }.toDouble / rows.size
    new ImageClassifier(classes, backbonePath, weights, means, scales, accuracy(training), accuracy(validation))
  }
  def load(modelDir: String): ImageClassifier = {
    val root = Paths.get(modelDir).toAbsolutePath.normalize()
    Using.resource(new DataInputStream(Files.newInputStream(root.resolve("classifier.bin")))) { in =>
      require(in.readUTF() == "KOJO-IMAGE-1", "Unsupported image classifier format")
      val count = in.readInt(); require(count >= 2 && count <= 10000, "Invalid class count")
      val classes = Vector.fill(count)(in.readUTF())
      val dims = in.readInt(); require(dims > 0 && dims <= 100000, "Invalid embedding size")
      val means = Array.fill(dims)(in.readDouble()); val scales = Array.fill(dims)(in.readDouble())
      val weights = Array.fill(count, dims + 1)(in.readDouble())
      new ImageClassifier(classes, root.resolve("backbone"), weights, means, scales, in.readDouble(), in.readDouble())
    }
  }
}
