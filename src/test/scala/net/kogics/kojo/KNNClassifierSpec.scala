package net.kogics.kojo

import dataframe._
import ml._
import org.scalatest.funsuite.AnyFunSuite
import tech.tablesaw.api.{DoubleColumn, StringColumn, Table}

class KNNClassifierSpec extends AnyFunSuite with CompanionFixtures {
  for ((k, expected) <- Seq(1 -> "Neem", 3 -> "Guava", 5 -> "Guava", 7 -> "Guava")) {
    test(s"garden-leaf prediction with k=$k is $expected") {
      val model = KNNClassifier.fit(csv("garden-leaves"), Seq("Length_mm", "Width_mm"), "Species", k)
      assert(model.predict(Array(21, 20)) == expected)
    }
  }

  for ((dataset, expected) <- Seq("sports-trials-skewed" -> 0.725, "sports-trials-balanced" -> 0.925)) {
    test(s"$dataset matches reference accuracy") {
      val model = KNNClassifier.fit(csv(dataset), Seq("Sprint_sec", "Endurance_min"), "Selected")
      near(model.accuracy(csv("sports-trials-test")), expected, 0.0001)
    }
  }

  test("irrigation classification matches reference training and test accuracy") {
    val (train, testData) = trainTestSplit(irrigation)
    val model = KNNClassifier.fit(train, Seq("Moisture", "Temp_C", "Humidity"), "WaterNeeded")
    near(model.accuracy(train), 11.0 / 12, 1e-9)
    near(model.accuracy(testData), 11.0 / 12, 1e-9)
    val output = new java.io.ByteArrayOutputStream()
    Console.withOut(output) { model.printConfusionTable(testData) }
    assert(output.toString("UTF-8").contains("Actual / Predicted"))
  }

  test("k=1 memorizes the irrigation training set") {
    val (train, _) = trainTestSplit(irrigation)
    val model = KNNClassifier.fit(train, Seq("Moisture", "Temp_C", "Humidity"), "WaterNeeded", 1)
    near(model.accuracy(train), 1)
  }

  test("constant features and tied votes produce a deterministic prediction") {
    val constant = Table.create("constant", DoubleColumn.create("x", Array(1.0, 1.0): _*),
      StringColumn.create("label", "A", "B"))
    assert(KNNClassifier.fit(constant, Seq("x"), "label", 2).predict(Array(1.0)) == "A")
  }

  test("classification rejects k=0") {
    intercept[IllegalArgumentException] {
      KNNClassifier.fit(csv("garden-leaves"), Seq("Length_mm"), "Species", 0)
    }
  }
}
