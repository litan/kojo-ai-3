package net.kogics.kojo

import dataframe._
import org.scalatest.Assertions
import tech.tablesaw.api.Table

private[kojo] trait CompanionFixtures extends Assertions {
  protected def csv(name: String): Table = {
    val url = getClass.getResource("/companion/" + name + ".csv")
    require(url != null, s"Missing test fixture $name")
    Table.read().csv(new java.io.File(url.toURI))
  }

  protected def near(actual: Double, expected: Double, tolerance: Double = 0.01): Unit =
    assert(math.abs(actual - expected) <= tolerance, s"Expected $expected, got $actual")

  protected def irrigation: Table = csv("smart-irrigation-messy")
    .dropMissing().dropDuplicates().filterRange("Moisture", 0, 100)
    .filterRange("Temp_C", 0, 60).filterRange("Humidity", 0, 100)
}
