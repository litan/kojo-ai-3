package net.kogics.kojo.nn

import java.io.{BufferedInputStream, DataInputStream}
import java.nio.file.{Files, Path, Paths}
import java.util.zip.GZIPInputStream
import ai.djl.ndarray.NDManager
import ai.djl.training.dataset.ArrayDataset
import scala.util.Using

object MnistOffline {
  final class Dataset private[MnistOffline] (builder: ArrayDataset.Builder, manager: NDManager)
      extends ArrayDataset(builder) with AutoCloseable {
    def close(): Unit = manager.close()
  }
  private def input(dir: Path, name: String): DataInputStream = {
    val plain = dir.resolve(name)
    val path = if (Files.isRegularFile(plain)) plain else dir.resolve(name + ".gz")
    require(Files.isRegularFile(path), s"Missing offline MNIST file: $plain (or .gz)")
    val raw = new BufferedInputStream(Files.newInputStream(path))
    try new DataInputStream(if (path.toString.endsWith(".gz")) new GZIPInputStream(raw) else raw)
    catch { case t: Throwable => raw.close(); throw t }
  }
  private def dataset(dir: Path, prefix: String, limit: Int, shuffle: Boolean): Dataset = {
    val manager = NDManager.newBaseManager()
    try Using.Manager { use =>
      val images = use(input(dir, prefix + "-images-idx3-ubyte"))
      val labels = use(input(dir, prefix + "-labels-idx1-ubyte"))
      require(images.readInt() == 2051 && labels.readInt() == 2049, "Invalid MNIST IDX magic number")
      val imageCount = images.readInt(); val labelCount = labels.readInt()
      require(imageCount > 0 && imageCount == labelCount, "MNIST image/label counts must match")
      require(images.readInt() == 28 && images.readInt() == 28, "MNIST images must be 28x28")
      val count = math.min(limit, imageCount)
      val pixels = new Array[Float](count * 784)
      for (i <- pixels.indices) pixels(i) = images.readUnsignedByte() / 255f
      val targets = Array.fill[Long](count)(labels.readUnsignedByte().toLong)
      require(targets.forall(n => n >= 0 && n <= 9), "Invalid MNIST label")
      val builder = new ArrayDataset.Builder().setData(manager.create(pixels).reshape(count.toLong, 784L))
        .optLabels(manager.create(targets)).setSampling(64, shuffle)
      new Dataset(builder, manager)
    }.get catch { case t: Throwable => manager.close(); throw t }
  }
  def load(dataDir: String, maxTrain: Int = 60000): (Dataset, Dataset) = {
    net.kogics.kojo.aiapp.OfflineModels.enable()
    require(maxTrain > 0, "maxTrain must be positive")
    val dir = Paths.get(dataDir)
    val train = dataset(dir, "train", maxTrain, true)
    try (train, dataset(dir, "t10k", 10000, false))
    catch { case t: Throwable => train.close(); throw t }
  }
}
