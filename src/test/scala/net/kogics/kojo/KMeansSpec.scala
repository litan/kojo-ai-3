package net.kogics.kojo

import ml._
import org.scalatest.funsuite.AnyFunSuite

class KMeansSpec extends AnyFunSuite with CompanionFixtures {
  test("the default seed produces reproducible cluster assignments") {
    val leaves = csv("garden-leaves")
    val first = KMeans.fit(leaves, "Length_mm", "Width_mm", 3)
    assert(first.labels.sameElements(KMeans.fit(leaves, "Length_mm", "Width_mm", 3).labels))
  }

  test("garden-leaf clusters have the reference purity") {
    val leaves = csv("garden-leaves")
    val model = KMeans.fit(leaves, "Length_mm", "Width_mm", 3)
    val purity = model.centroids.indices.map { cluster =>
      leaves.stringColumn("Species").asObjectArray().zip(model.labels).filter(_._2 == cluster)
        .groupBy(_._1).values.map(_.length).max
    }.sum.toDouble / leaves.rowCount()
    near(purity * 100, 97.2, 0.1)
  }

  test("clustering builds a chart with cluster and centroid series") {
    val model = KMeans.fit(csv("garden-leaves"), "Length_mm", "Width_mm", 3)
    val chart = model.buildClusterChart("Check")
    assert(chart.getSeriesMap.size() == 4)
    assert(chart.getSeriesMap.containsKey("Centroids"))
  }
}
