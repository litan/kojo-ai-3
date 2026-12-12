package net.kogics.kojo.aiapp

import java.awt.image.BufferedImage
import java.nio.file.{Files, Path, Paths}
import java.util.Locale
import javax.imageio.ImageIO
import scala.jdk.CollectionConverters._
import scala.util.Using
import ai.djl.{Device, Model}
import ai.djl.inference.Predictor
import ai.djl.modality.Classifications
import ai.djl.modality.cv.Image
import ai.djl.modality.cv.transform.{Normalize, Resize, ToTensor}
import ai.djl.modality.cv.translator.ImageClassificationTranslator
import ai.djl.ndarray.{NDArray, NDList}
import ai.djl.ndarray.types.{DataType, Shape}
import ai.djl.nn.{Block, Parameter, SequentialBlock}
import ai.djl.nn.core.Linear
import ai.djl.pytorch.engine.{PtNDManager, PtSymbolBlock}
import ai.djl.pytorch.jni.JniUtils
import ai.djl.repository.zoo.{Criteria, ZooModel}
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.ConstantInitializer
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.translate.{Batchifier, Pipeline, Translator, TranslatorContext}

/** Frozen local ResNet-18 features followed by a trainable softmax head. */
final class ImageClassifier private (
    val classes: Vector[String],
    private val model: Model,
    private val backbone: Option[ZooModel[Image, Array[Float]]],
    val trainAccuracy: Double,
    val valAccuracy: Double
) extends AutoCloseable {
  private val predictor = ImageClassifier.newPredictor(model, classes)
  private var closed = false

  def predict(img: BufferedImage): Seq[(String, Double)] = synchronized {
    require(!closed, "Image classifier is closed")
    require(img != null, "Image must not be null")
    // PyTorch gradMode is thread-local and defaults to true on UI/worker threads.
    val prevGradMode = JniUtils.isGradMode()
    if (prevGradMode) JniUtils.setGradMode(false)
    try {
      val probs = predictor.predict(bufferedImageToDjlImage(img)).getProbabilities.asScala
      classes.zip(probs.map(_.doubleValue)).sortBy { case (name, probability) => (-probability, name) }
    } finally {
      if (prevGradMode) JniUtils.setGradMode(true)
    }
  }

  def auditFolder(auditDir: String): Unit = {
    synchronized { require(!closed, "Image classifier is closed") }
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
    Files.createDirectories(target)
    model.setProperty("Epoch", "0")
    model.setProperty("ClassCount", classes.size.toString)
    classes.zipWithIndex.foreach { case (name, i) => model.setProperty(s"Class.$i", name) }
    model.setProperty("TrainAccuracy", trainAccuracy.toString)
    model.setProperty("ValAccuracy", valAccuracy.toString)
    // Remove any higher-numbered checkpoints so DJL load() always picks image-classifier-0000.params.
    Using.resource(Files.list(target)) { stream =>
      stream.iterator().asScala
        .filter(p => Files.isRegularFile(p) && p.getFileName.toString.matches(s"${ImageClassifier.ModelName}-\\d+\\.params"))
        .foreach(Files.deleteIfExists)
    }
    model.save(target, ImageClassifier.ModelName)
  }

  def close(): Unit = synchronized {
    if (!closed) {
      closed = true
      ImageClassifier.closeAll(Seq[AutoCloseable](predictor, model) ++ backbone)
    }
  }
}

object ImageClassifier {
  private val ImageSize = 224
  private val ModelName = "image-classifier"
  private val ImageNetMean = Array(0.485f, 0.456f, 0.406f)
  private val ImageNetStd = Array(0.229f, 0.224f, 0.225f)
  private val ImageExtensions = Set(".jpg", ".jpeg", ".png", ".bmp")

  private class EmbeddingTranslator extends Translator[Image, Array[Float]] {
    private val pipeline = new Pipeline()
      .add(new Resize(ImageSize, ImageSize))
      .add(new ToTensor())
      .add(new Normalize(ImageNetMean, ImageNetStd))
    def processInput(ctx: TranslatorContext, image: Image): NDList =
      pipeline.transform(new NDList(image.toNDArray(ctx.getNDManager)))
    def processOutput(ctx: TranslatorContext, output: NDList): Array[Float] = output.singletonOrThrow().toFloatArray
    override def getBatchifier: Batchifier = Batchifier.STACK
  }

  private def closeAll(resources: Seq[AutoCloseable]): Unit = {
    var firstError: Throwable = null
    resources.foreach { r =>
      try r.close()
      catch {
        case t: Throwable =>
          if (firstError == null) firstError = t
          else firstError.addSuppressed(t)
      }
    }
    if (firstError != null) throw firstError
  }

  private def openBackbone(dir: Path): ZooModel[Image, Array[Float]] = {
    OfflineModels.enable()
    require(Files.isDirectory(dir), s"Missing offline ResNet-18 embedding directory: $dir")
    Criteria.builder()
      .setTypes(classOf[Image], classOf[Array[Float]])
      .optEngine("PyTorch")
      .optDevice(Device.cpu())
      .optModelPath(dir)
      .optModelName("resnet18_embedding")
      .optOption("trainParam", "false")
      .optTranslator(new EmbeddingTranslator())
      .build()
      .loadModel()
  }

  private def buildTransferBlock(baseBlock: Block, head: Linear): SequentialBlock = {
    val block = new SequentialBlock() {
      // DJL's AbstractBaseBlock.loadMetadata restores inputShapes without inputNames,
      // which otherwise makes describeInput() fail if a loaded classifier is re-saved.
      inputNames = java.util.Collections.singletonList("data0")
    }
    block.add(baseBlock)
    // ResNet-18 embedding outputs (batch, C, 1, 1); squeeze spatial dimensions to (batch, C).
    block.addSingleton((nd: NDArray) => nd.squeeze(Array(2, 3)))
    block.add(head)
    block
  }

  private def newPredictor(model: Model, classes: Vector[String]): Predictor[Image, Classifications] = {
    val translator = ImageClassificationTranslator.builder()
      .addTransform(new Resize(ImageSize, ImageSize))
      .addTransform(new ToTensor())
      .addTransform(new Normalize(ImageNetMean, ImageNetStd))
      .optApplySoftmax(true)
      .optSynset(classes.asJava)
      .optTopK(classes.size)
      .build()
    model.newPredictor(translator)
  }

  private[aiapp] def readImage(path: Path): BufferedImage = {
    val image = ImageIO.read(path.toFile)
    require(image != null, s"Unreadable image: $path")
    image
  }

  private[aiapp] def imageFiles(dir: Path): Vector[Path] = {
    require(Files.isDirectory(dir), s"Missing photo directory: $dir")
    Using.resource(Files.list(dir)) { stream =>
      stream.iterator().asScala
        .filter { p =>
          val name = p.getFileName.toString.toLowerCase(Locale.ROOT)
          Files.isRegularFile(p) && ImageExtensions.exists(name.endsWith)
        }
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

  private def standardize(x: Array[Float], means: Array[Double], scales: Array[Double]): Array[Float] =
    Array.tabulate(x.length)(j => ((x(j).toDouble - means(j)) / scales(j)).toFloat)

  // Absorb feature standardization into the Linear head so inference needs no extra metadata:
  // w'_j = w_j / scale_j, b' = b - sum_j(w_j * mean_j / scale_j).
  private def foldStandardization(head: Linear, count: Int, means: Array[Double], scales: Array[Double]): Unit = {
    val dims = means.length
    val params = head.getParameters
    val weights = params.get("weight").getArray.toFloatArray
    val biases = params.get("bias").getArray.toFloatArray
    val foldedWeights = new Array[Float](count * dims)
    val foldedBiases = new Array[Float](count)
    var c = 0
    while (c < count) {
      val rowOffset = c * dims
      var biasShift = 0.0
      var j = 0
      while (j < dims) {
        val scaledWeight = weights(rowOffset + j).toDouble / scales(j)
        foldedWeights(rowOffset + j) = scaledWeight.toFloat
        biasShift += scaledWeight * means(j)
        j += 1
      }
      foldedBiases(c) = (biases(c).toDouble - biasShift).toFloat
      c += 1
    }
    params.get("weight").getArray.set(foldedWeights)
    params.get("bias").getArray.set(foldedBiases)
  }

  private def parseMetric(model: Model, key: String): Double = {
    val raw = Option(model.getProperty(key))
      .getOrElse(throw new IllegalArgumentException(s"Missing saved classifier metric: $key"))
    val value = raw.toDouble
    require(java.lang.Double.isFinite(value) && value >= 0.0 && value <= 1.0, s"Invalid $key: $raw")
    value
  }

  def train(dataDir: String, epochs: Int = 3, seed: Long = 42, backboneDir: String): ImageClassifier = {
    require(epochs > 0, "epochs must be positive")
    val files = labeledImages(Paths.get(dataDir))
    val classes = files.map(_._2).distinct.sorted
    require(
      classes.size >= 2 && classes.forall(c => files.count(_._2 == c) >= 2),
      "Provide at least two images for each of at least two classes"
    )
    val classIndex = classes.zipWithIndex.toMap
    val rng = new scala.util.Random(seed)
    val backbonePath = Paths.get(backboneDir).toAbsolutePath.normalize()
    val backbone = openBackbone(backbonePath)
    var model: Model = null
    try {
      val baseBlock = backbone.getBlock
      baseBlock.freezeParameters(true)
      // Extract frozen ResNet-18 embeddings once so CPU training only iterates over the tiny head.
      val embedded = Using.resource(backbone.newPredictor()) { predictor =>
        files.map { case (path, label) =>
          (predictor.predict(bufferedImageToDjlImage(readImage(path))), classIndex(label))
        }
      }
      // Split within each class so tiny classroom datasets retain every label.
      val splits = classes.indices.map { c =>
        val shuffled = rng.shuffle(embedded.filter(_._2 == c))
        shuffled.splitAt(math.max(1, math.min(shuffled.size - 1, (shuffled.size * 0.8).toInt)))
      }
      val training = splits.flatMap(_._1)
      val validation = splits.flatMap(_._2)
      val dims = training.head._1.length
      require(dims > 0 && embedded.forall(_._1.length == dims), "Backbone produced inconsistent embedding dimensions")

      val means = Array.tabulate(dims) { j =>
        var sum = 0.0
        training.foreach(r => sum += r._1(j).toDouble)
        sum / training.size
      }
      val scales = Array.tabulate(dims) { j =>
        var sumSq = 0.0
        training.foreach { r =>
          val d = r._1(j).toDouble - means(j)
          sumSq += d * d
        }
        math.max(1e-6, math.sqrt(sumSq / training.size))
      }
      val standardizedTrain = training.map { case (x, label) => (standardize(x, means, scales), label) }

      model = Model.newInstance(ModelName, Device.cpu(), "PyTorch")
      val head = Linear.builder().setUnits(classes.size).build()
      head.setInitializer(new ConstantInitializer(0f), Parameter.Type.WEIGHT)
      head.setInitializer(new ConstantInitializer(0f), Parameter.Type.BIAS)
      val transferBlock = buildTransferBlock(baseBlock, head)
      model.setBlock(transferBlock)
      transferBlock.initialize(model.getNDManager, DataType.FLOAT32, new Shape(1, 3, ImageSize, ImageSize))

      val optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(0.01f)).build()
      Using.resource(model.getNDManager.newSubManager()) { trainingManager =>
        Using.resource(trainingManager.getEngine.newParameterServer(optimizer)) { ps =>
          val parameters = new ParameterStore(trainingManager, false)
          parameters.setParameterServer(ps, Array(Device.cpu()))
          try {
            val loss = Loss.softmaxCrossEntropyLoss()
            // Keep single-example SGD and deterministic seeded shuffling.
            // Use DJL's ParameterStore directly: Trainer.step in DJL 0.30 rejects valid
            // equal-and-opposite softmax gradients because it checks their signed sum.
            for (_ <- 0 until epochs; (x, label) <- rng.shuffle(standardizedTrain)) {
              Using.resource(trainingManager.newSubManager()) { manager =>
                val data = new NDList(manager.create(x, new Shape(1, dims)))
                val labels = new NDList(manager.create(Array(label)))
                Using.resource(manager.getEngine.newGradientCollector()) { collector =>
                  val logits = head.forward(parameters, data, true)
                  collector.backward(loss.evaluate(labels, logits))
                }
                parameters.updateAllParameters()
              }
            }
          } finally parameters.sync()
        }
      }

      foldStandardization(head, classes.size, means, scales)
      head.freezeParameters(true)

      val (trainAccuracy, valAccuracy) = Using.resource(model.getNDManager.newSubManager()) { evalManager =>
        val evalParams = new ParameterStore(evalManager, false)
        def accuracy(rows: Seq[(Array[Float], Int)]): Double = rows.count { case (x, label) =>
          Using.resource(evalManager.newSubManager()) { stepManager =>
            val logits = head.forward(evalParams, new NDList(stepManager.create(x, new Shape(1, dims))), false)
            val probs = logits.singletonOrThrow().softmax(-1).toFloatArray
            probs.indices.maxBy(probs) == label
          }
        }.toDouble / rows.size
        (accuracy(training), accuracy(validation))
      }

      new ImageClassifier(classes, model, Some(backbone), trainAccuracy, valAccuracy)
    } catch {
      case t: Throwable =>
        try if (model != null) model.close() finally backbone.close()
        throw t
    }
  }

  def load(modelDir: String): ImageClassifier = {
    OfflineModels.enable()
    val root = Paths.get(modelDir).toAbsolutePath.normalize()
    require(Files.isDirectory(root), s"Missing image classifier directory: $root")
    val model = Model.newInstance(ModelName, Device.cpu(), "PyTorch")
    try {
      val baseBlock = new PtSymbolBlock(model.getNDManager.asInstanceOf[PtNDManager])
      val head = Linear.builder().setUnits(1).build()
      // DJL restores the actual output unit count from saved Linear parameters.
      model.setBlock(buildTransferBlock(baseBlock, head))
      model.load(root, ModelName)
      model.getBlock.freezeParameters(true)
      val countStr = Option(model.getProperty("ClassCount"))
        .getOrElse(throw new IllegalArgumentException(s"Missing classifier metadata in $root"))
      val count = countStr.toInt
      require(count >= 2 && count <= 10000, "Invalid class count")
      val classes = Vector.tabulate(count) { i =>
        Option(model.getProperty(s"Class.$i"))
          .filter(_.nonEmpty)
          .getOrElse(throw new IllegalArgumentException(s"Missing class label $i in $root"))
      }
      require(classes.distinct.size == classes.size, "Duplicate class labels in saved classifier")
      require(head.getParameters.get("bias").getArray.size() == count, "Saved classifier head does not match class count")
      val trainAccuracy = parseMetric(model, "TrainAccuracy")
      val valAccuracy = parseMetric(model, "ValAccuracy")
      new ImageClassifier(classes, model, backbone = None, trainAccuracy, valAccuracy)
    } catch {
      case t: Throwable =>
        model.close()
        throw t
    }
  }
}
