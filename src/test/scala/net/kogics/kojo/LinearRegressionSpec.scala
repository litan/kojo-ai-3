package net.kogics.kojo

import ml._
import org.scalatest.funsuite.AnyFunSuite
import tech.tablesaw.api.{DoubleColumn, Table}

class LinearRegressionSpec extends AnyFunSuite with CompanionFixtures {
  test("crop regression matches reference coefficients and error") {
    val crop = csv("crop-rainfall-yield")
    val regression = LinearRegression.fit(crop, "Rainfall_mm", "Yield_kg")
    near(regression.slope, 2.347)
    near(regression.intercept, 129.06)
    near(regression.rmse, 31.16)
    near(rmseOf(crop, "Rainfall_mm", "Yield_kg", x => 2 * x + 200), 94.4)
  }

  test("regression builds a chart with data, learned fit, and comparison series") {
    val regression = LinearRegression.fit(csv("crop-rainfall-yield"), "Rainfall_mm", "Yield_kg")
    val chart = regression.buildFitChart("Check", Some("Guess" -> ((x: Double) => 2 * x + 200)))
    assert(chart.getSeriesMap.keySet().containsAll(java.util.Arrays.asList("Data", "Learned", "Guess")))
  }

  test("regression rejects a constant input feature") {
    val constant = Table.create("constant", DoubleColumn.create("x", Array(1.0, 1.0): _*))
    intercept[IllegalArgumentException] { LinearRegression.fit(constant, "x", "x") }
  }
}
