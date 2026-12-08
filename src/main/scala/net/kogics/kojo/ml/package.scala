package net.kogics.kojo

import tech.tablesaw.api.Table

package object ml {
  private[ml] def numeric(df: Table, names: Seq[String]): Array[Array[Double]] = {
    require(df.rowCount() > 0, "Dataset must contain rows")
    require(names.nonEmpty, "At least one feature is required")
    val cols = names.map(n => df.numberColumn(n).asDoubleArray())
    val rows = Array.tabulate(df.rowCount())(r => cols.map(_(r)).toArray)
    require(rows.forall(_.forall(java.lang.Double.isFinite)), "Numeric data must be finite and contain no missing values")
    rows
  }
  def trainTestSplit(df: Table, trainRatio: Double = 0.8, seed: Long = 42): (Table, Table) = {
    require(trainRatio > 0 && trainRatio < 1, "trainRatio must be between 0 and 1")
    val indices = (0 until df.rowCount()).toArray
    val rng = new java.util.Random(seed)
    for (i <- indices.length - 1 to 1 by -1) {
      val j = rng.nextInt(i + 1)
      val old = indices(i); indices(i) = indices(j); indices(j) = old
    }
    val cut = math.floor(indices.length * trainRatio).toInt
    require(cut > 0 && cut < indices.length, "Split must contain training and test rows")
    (df.rows(indices.take(cut): _*), df.rows(indices.drop(cut): _*))
  }
  def rmseOf(df: Table, xCol: String, yCol: String, fn: Double => Double): Double = {
    val rows = numeric(df, Seq(xCol, yCol))
    math.sqrt(rows.map(r => math.pow(fn(r(0)) - r(1), 2)).sum / rows.length)
  }
}
