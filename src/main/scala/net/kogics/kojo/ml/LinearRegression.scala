package net.kogics.kojo.ml

import tech.tablesaw.api.Table
import org.knowm.xchart.{XYChart, XYChartBuilder, XYSeries}
import org.knowm.xchart.style.lines.SeriesLines
import org.knowm.xchart.style.markers.SeriesMarkers

final class LinearRegression private (val slope: Double, val intercept: Double, val rmse: Double,
    xs: Array[Double], ys: Array[Double], xCol: String, yCol: String) {
  def predict(x: Double): Double = slope * x + intercept
  def buildFitChart(title: String, compareFn: Option[(String, Double => Double)] = None): XYChart = {
    val chart = new XYChartBuilder().width(800).height(550).title(title).xAxisTitle(xCol).yAxisTitle(yCol).build()
    chart.addSeries("Data", xs, ys).setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Scatter)
    val lineX = Array.tabulate(101)(i => xs.min + (xs.max - xs.min) * i / 100.0)
    chart.addSeries("Learned", lineX, lineX.map(predict)).setMarker(SeriesMarkers.NONE)
    compareFn.foreach { case (name, fn) =>
      chart.addSeries(name, lineX, lineX.map(fn)).setMarker(SeriesMarkers.NONE).setLineStyle(SeriesLines.DASH_DASH)
    }
    chart
  }
}
object LinearRegression {
  def fit(df: Table, xCol: String, yCol: String): LinearRegression = {
    val rows = numeric(df, Seq(xCol, yCol))
    val xs = rows.map(_(0)); val ys = rows.map(_(1))
    val xm = xs.sum / xs.length; val ym = ys.sum / ys.length
    val denominator = xs.map(x => math.pow(x - xm, 2)).sum
    require(denominator > 0, "Regression needs at least two distinct X values")
    val slope = xs.zip(ys).map { case (x, y) => (x - xm) * (y - ym) }.sum / denominator
    val intercept = ym - slope * xm
    new LinearRegression(slope, intercept, rmseOf(df, xCol, yCol, x => slope * x + intercept), xs, ys, xCol, yCol)
  }
}
