package net.kogics.kojo.ml

import tech.tablesaw.api.Table

final class KNNClassifier private (rows: Array[Array[Double]], labels: Array[String],
    features: Seq[String], label: String, k: Int) {
  private val means = features.indices.map(i => rows.map(_(i)).sum / rows.length).toArray
  private val stds = features.indices.map(i => math.sqrt(rows.map(r => math.pow(r(i) - means(i), 2)).sum / rows.length)).toArray
  private def scale(point: Array[Double]): Array[Double] = point.indices.map { i =>
    if (stds(i) == 0) 0.0 else (point(i) - means(i)) / stds(i)
  }.toArray
  private val training = rows.map(scale)
  def predict(point: Array[Double]): String = {
    require(point.length == features.length && point.forall(java.lang.Double.isFinite), "Prediction must contain one finite number per feature")
    val scaled = scale(point)
    val neighbors = training.indices.sortBy { i =>
      (training(i).indices.map(j => math.pow(training(i)(j) - scaled(j), 2)).sum, i)
    }.take(k)
    neighbors.map(labels).groupMapReduce(identity)(_ => 1)(_ + _).toSeq.sortBy { case (name, count) => (-count, name) }.head._1
  }
  private def results(df: Table): Seq[(String, String)] = {
    val rows = numeric(df, features)
    val actual = df.stringColumn(label)
    rows.indices.map(i => (actual.get(i), predict(rows(i))))
  }
  def accuracy(testDf: Table): Double = {
    val pairs = results(testDf)
    pairs.count { case (a, p) => a == p }.toDouble / pairs.size
  }
  def printConfusionTable(testDf: Table): Unit = {
    val pairs = results(testDf)
    val classes = (labels.toSeq ++ pairs.flatMap(p => Seq(p._1, p._2))).distinct.sorted
    println("Actual / Predicted\t" + classes.mkString("\t"))
    classes.foreach(a => println(a + "\t" + classes.map(p => pairs.count(_ == ((a, p)))).mkString("\t")))
  }
  def printGroupReport(testDf: Table, groupCol: String): Unit = {
    println(f"Overall Accuracy: ${accuracy(testDf) * 100}%.1f%% (n=${testDf.rowCount()})")
    val groups = testDf.stringColumn(groupCol)
    (0 until testDf.rowCount()).groupBy(groups.get).toSeq.sortBy(_._1).foreach { case (group, indices) =>
      println(f"$group: ${accuracy(testDf.rows(indices: _*)) * 100}%.1f%% (n=${indices.size})")
    }
  }
}
object KNNClassifier {
  def fit(df: Table, features: Seq[String], label: String, k: Int = 5): KNNClassifier = {
    val rows = numeric(df, features)
    require(k > 0 && k <= rows.length, "k must be between 1 and the training row count")
    val labels = df.stringColumn(label)
    require((0 until df.rowCount()).forall(i => !labels.isMissing(i)), "Labels must not be missing")
    new KNNClassifier(rows, Array.tabulate(rows.length)(labels.get), features, label, k)
  }
}
