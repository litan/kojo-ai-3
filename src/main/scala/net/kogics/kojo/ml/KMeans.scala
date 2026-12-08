package net.kogics.kojo.ml

import tech.tablesaw.api.Table
import org.knowm.xchart.{XYChart, XYChartBuilder, XYSeries}
import org.knowm.xchart.style.markers.SeriesMarkers

final class KMeans private (val labels: Array[Int], val centroids: Seq[(Double, Double)],
    rows: Array[Array[Double]], xCol: String, yCol: String) {
  def buildClusterChart(title: String): XYChart = {
    val chart = new XYChartBuilder().width(800).height(550).title(title).xAxisTitle(xCol).yAxisTitle(yCol).build()
    chart.getStyler.setDefaultSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Scatter)
    centroids.indices.foreach { cluster =>
      val points = rows.indices.filter(labels(_) == cluster).map(rows)
      if (points.nonEmpty) chart.addSeries(s"Cluster $cluster", points.map(_(0)).toArray, points.map(_(1)).toArray)
    }
    chart.addSeries("Centroids", centroids.map(_._1).toArray, centroids.map(_._2).toArray).setMarker(SeriesMarkers.CROSS)
    chart
  }
}
object KMeans {
  private def dist(a: Array[Double], b: Array[Double]): Double = a.indices.map(i => math.pow(a(i) - b(i), 2)).sum
  def fit(df: Table, xCol: String, yCol: String, k: Int, seed: Long = 42, maxIters: Int = 30): KMeans = {
    val rows = numeric(df, Seq(xCol, yCol))
    require(k > 0 && k <= rows.map(_.toSeq).distinct.length, "k must not exceed the number of distinct points")
    require(maxIters > 0, "maxIters must be positive")
    val rng = new java.util.Random(seed)
    val centers = scala.collection.mutable.ArrayBuffer(rows(rng.nextInt(rows.length)).clone())
    while (centers.length < k) {
      val distances = rows.map(r => centers.map(dist(r, _)).min)
      val target = rng.nextDouble() * distances.sum
      var index = 0; var cumulative = distances(0)
      while (index < rows.length - 1 && (cumulative <= target || distances(index) == 0)) {
        index += 1; cumulative += distances(index)
      }
      centers += rows(index).clone()
    }
    def assignments(): Array[Int] = rows.map(r => centers.indices.minBy(c => (dist(r, centers(c)), c)))
    var labels = assignments()
    var iteration = 0; var done = false
    while (iteration < maxIters && !done) {
      centers.indices.foreach { c =>
        val members = rows.indices.filter(labels(_) == c)
        centers(c) = if (members.nonEmpty) Array.tabulate(2)(j => members.map(i => rows(i)(j)).sum / members.size)
        else rows(rows.indices.maxBy(i => dist(rows(i), centers(labels(i))))).clone()
      }
      val next = assignments()
      done = labels.sameElements(next); labels = next; iteration += 1
    }
    val order = centers.indices.sortBy(i => (centers(i)(0), centers(i)(1)))
    val remap = order.zipWithIndex.toMap
    new KMeans(labels.map(remap), order.map(i => (centers(i)(0), centers(i)(1))).toVector, rows, xCol, yCol)
  }
}
