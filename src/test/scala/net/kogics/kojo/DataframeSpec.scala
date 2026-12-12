package net.kogics.kojo

import dataframe._
import ml.trainTestSplit
import org.scalatest.funsuite.AnyFunSuite
import tech.tablesaw.api.{DoubleColumn, IntColumn, Table}

class DataframeSpec extends AnyFunSuite with CompanionFixtures {
  test("deduplication preserves numeric precision, column types, and the source table") {
    val source = Table.create("typed",
      DoubleColumn.create("x", Array(1.00000001, 1.00000002, 1.00000001): _*),
      IntColumn.create("y", Array(1, 2, 1): _*))
    val dedup = source.dropDuplicates()
    assert(dedup.rowCount() == 2)
    assert(dedup.column(1).isInstanceOf[IntColumn])
    assert(source.rowCount() == 3)
    assert(source.filterRange("y", 1, 1).rowCount() == 2)
  }

  test("irrigation cleaning reduces 75 raw rows to 60 valid rows") {
    assert(csv("smart-irrigation-messy").rowCount() == 75)
    assert(irrigation.rowCount() == 60)
  }

  test("the default train/test split is reproducible and uses a 48/12 split") {
    val clean = irrigation
    val (train, testData) = trainTestSplit(clean)
    assert(train.rowCount() == 48)
    assert(testData.rowCount() == 12)
    assert(train.toString == trainTestSplit(clean)._1.toString)
  }

  test("train/test splitting rejects a training fraction of one") {
    intercept[IllegalArgumentException] { trainTestSplit(irrigation, 1.0) }
  }
}
