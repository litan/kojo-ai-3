package net.kogics.kojo

import dataframe._
import ml._
import tech.tablesaw.api.{DoubleColumn, IntColumn, StringColumn, Table}

object CompanionChecks {
  private def csv(name: String): Table = {
    val url = getClass.getResource("/companion/" + name + ".csv")
    require(url != null, s"Missing test fixture $name")
    Table.read().csv(new java.io.File(url.toURI))
  }
  private def near(actual: Double, expected: Double, tolerance: Double = 0.01): Unit =
    assert(math.abs(actual - expected) <= tolerance, s"Expected $expected, got $actual")
  private def rejects(action: => Any): Unit = {
    try { action; sys.error("Expected IllegalArgumentException") }
    catch { case _: IllegalArgumentException => () }
  }
  def main(args: Array[String]): Unit = {
    val tiny = Table.create("typed", DoubleColumn.create("x", Array(1.00000001, 1.00000002, 1.00000001): _*),
      IntColumn.create("y", Array(1, 2, 1): _*))
    val dedup = tiny.dropDuplicates()
    assert(dedup.rowCount() == 2 && dedup.column(1).isInstanceOf[IntColumn])
    assert(tiny.rowCount() == 3 && tiny.filterRange("y", 1, 1).rowCount() == 2)
    val scaler = new preprocess.StandardScaler()
    assert(scaler.fitTransform(Array(3.0, 3.0)).sameElements(Array(0.0, 0.0)))
    val crop = csv("crop-rainfall-yield")
    val regression = LinearRegression.fit(crop, "Rainfall_mm", "Yield_kg")
    near(regression.slope, 2.347); near(regression.intercept, 129.06); near(regression.rmse, 31.16)
    near(rmseOf(crop, "Rainfall_mm", "Yield_kg", x => 2 * x + 200), 94.4)
    regression.buildFitChart("Check", Some("Guess" -> ((x: Double) => 2 * x + 200)))
    val leaves = csv("garden-leaves")
    for ((k, expected) <- Seq(1 -> "Neem", 3 -> "Guava", 5 -> "Guava", 7 -> "Guava"))
      assert(KNNClassifier.fit(leaves, Seq("Length_mm", "Width_mm"), "Species", k).predict(Array(21, 20)) == expected)
    val km = KMeans.fit(leaves, "Length_mm", "Width_mm", 3)
    assert(km.labels.sameElements(KMeans.fit(leaves, "Length_mm", "Width_mm", 3).labels))
    val purity = km.centroids.indices.map { cluster =>
      leaves.stringColumn("Species").asObjectArray().zip(km.labels).filter(_._2 == cluster)
        .groupBy(_._1).values.map(_.length).max
    }.sum.toDouble / leaves.rowCount()
    println(s"JVM KMeans centers=${km.centroids} purity=$purity")
    near(purity * 100, 97.2, 0.1)
    km.buildClusterChart("Check")
    val sportsTest = csv("sports-trials-test")
    val features = Seq("Sprint_sec", "Endurance_min")
    near(KNNClassifier.fit(csv("sports-trials-skewed"), features, "Selected").accuracy(sportsTest), 0.725, 0.0001)
    near(KNNClassifier.fit(csv("sports-trials-balanced"), features, "Selected").accuracy(sportsTest), 0.925, 0.0001)
    val raw = csv("smart-irrigation-messy")
    val clean = raw.dropMissing().dropDuplicates().filterRange("Moisture", 0, 100)
      .filterRange("Temp_C", 0, 60).filterRange("Humidity", 0, 100)
    assert(raw.rowCount() == 75 && clean.rowCount() == 60)
    val (train, test) = trainTestSplit(clean)
    assert(train.rowCount() == 48 && test.rowCount() == 12)
    assert(train.toString == trainTestSplit(clean)._1.toString)
    val knn = KNNClassifier.fit(train, Seq("Moisture", "Temp_C", "Humidity"), "WaterNeeded")
    near(knn.accuracy(train), 11.0 / 12, 1e-9)
    near(knn.accuracy(test), 11.0 / 12, 1e-9)
    println(s"JVM irrigation train=${knn.accuracy(train)} test=${knn.accuracy(test)}")
    knn.printConfusionTable(test)
    near(KNNClassifier.fit(train, Seq("Moisture", "Temp_C", "Humidity"), "WaterNeeded", 1).accuracy(train), 1)
    val k1Test = KNNClassifier.fit(train, Seq("Moisture", "Temp_C", "Humidity"), "WaterNeeded", 1).accuracy(test)
    println(s"JVM irrigation k1 test=$k1Test")
    val constant = Table.create("constant", DoubleColumn.create("x", Array(1.0, 1.0): _*), StringColumn.create("label", "A", "B"))
    assert(KNNClassifier.fit(constant, Seq("x"), "label", 2).predict(Array(1.0)) == "A")
    rejects(LinearRegression.fit(constant, "x", "x"))
    rejects(KNNClassifier.fit(leaves, Seq("Length_mm"), "Species", 0))
    rejects(trainTestSplit(clean, 1.0))
    near(aiapp.FaceVerifier.cosineSimilarity(Array(1f, 0f), Array(1f, 0f)), 1)
    near(aiapp.FaceVerifier.cosineSimilarity(Array(1f, 0f), Array(0f, 1f)), 0.5)
    near(aiapp.FaceVerifier.cosineSimilarity(Array(1f, 0f), Array(-1f, 0f)), 0)
    rejects(aiapp.FaceVerifier.cosineSimilarity(Array(0f), Array(1f)))
    rejects(aiapp.FaceVerifier.cosineSimilarity(Array(1f), Array(1f, 0f)))
    rejects(aiapp.FaceVerifier.cosineSimilarity(Array.empty[Float], Array.empty[Float]))
    rejects(aiapp.FaceVerifier.cosineSimilarity(Array(Float.NaN), Array(1f)))
    rejects(aiapp.FaceVerifier.cosineSimilarity(Array(1f), Array(Float.PositiveInfinity)))
    for (threshold <- Seq(-0.01f, 1.01f, Float.NaN))
      rejects(aiapp.FaceVerifier.comparePhotoPairs("/unused", threshold, "/unused", "/unused"))
    println("Companion checks passed")
  }
}
