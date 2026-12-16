package net.kogics.kojo

import ml.{ClusterPlayground, Point2D}
import org.scalatest.funsuite.AnyFunSuite

class ClusterPlaygroundSpec extends AnyFunSuite with CompanionFixtures {

  test("mystery-leaves converges step-by-step into 3 high-purity groups") {
    val leaves = csv("garden-leaves")
    val species = leaves.stringColumn("Species").asObjectArray()
    val pg = ClusterPlayground(k = 3, preset = "mystery-leaves", seed = 42L)

    assert(pg.points.size == 36)
    assert(pg.points.forall(p => p.x >= 0.05 && p.x <= 0.95 && p.y >= 0.05 && p.y <= 0.95))
    assert(pg.iteration == 0)
    assert(!pg.isConverged)
    assert(pg.assignments.forall(_ == -1))

    // Exercise explicit assignStep + recenterStep on the first iteration.
    assert(pg.assignStep())
    assert(pg.assignments.forall(a => a >= 0 && a < 3))
    val spreadAfterFirstAssign = pg.averageSpread
    assert(spreadAfterFirstAssign > 0.0)
    pg.recenterStep()
    assert(pg.iteration == 1)

    // Finish step-by-step via step() / runToConvergence().
    val remaining = pg.runToConvergence(maxIters = 50)
    assert(pg.isConverged)
    assert(pg.iteration <= 15, s"Expected fast convergence, took ${pg.iteration} iterations")
    assert(remaining >= 0)
    assert(pg.groupCounts.size == 3)
    assert(pg.groupCounts.forall(_ > 0))
    assert(pg.groupCounts.sum == 36)
    assert(pg.averageSpread <= spreadAfterFirstAssign + 1e-9)

    // Verify discovered clusters closely align with the 3 natural leaf species.
    val purity = (0 until 3).map { cluster =>
      species.zip(pg.assignments).filter(_._2 == cluster)
        .groupBy(_._1).values.map(_.length).max
    }.sum.toDouble / species.length
    assert(purity >= 0.90, s"Expected >= 90% natural cluster purity on mystery-leaves, got ${purity * 100}%")

    // Once converged, further steps are no-ops.
    val iterAtConvergence = pg.iteration
    assert(!pg.step())
    assert(pg.iteration == iterAtConvergence)
  }

  test("same seed is reproducible and reseed changes starting centroids") {
    val a = ClusterPlayground(k = 3, preset = "mystery-leaves", seed = 42L)
    val b = ClusterPlayground(k = 3, preset = "mystery-leaves", seed = 42L)
    a.runToConvergence()
    b.runToConvergence()
    assert(a.assignments == b.assignments)
    assert(a.centroids == b.centroids)

    val beforeReseed = a.centroids
    a.reseed(99L)
    assert(a.iteration == 0)
    assert(!a.isConverged)
    assert(a.assignments.forall(_ == -1))
    assert(a.centroids != beforeReseed)
    a.runToConvergence()
    assert(a.isConverged)
  }

  test("changing k creates the requested number of groups") {
    for (k <- Seq(2, 3, 4, 5)) {
      val pg = ClusterPlayground(k = k, preset = "mystery-leaves", seed = 42L)
      pg.runToConvergence()
      assert(pg.isConverged)
      assert(pg.centroids.size == k)
      assert(pg.groupCounts.size == k)
      assert(pg.groupCounts.sum == pg.points.size)
      assert(pg.groupCounts.forall(_ > 0))
    }

    val dynamic = ClusterPlayground(k = 3, preset = "mystery-leaves", seed = 42L)
    dynamic.runToConvergence()
    dynamic.setK(5)
    assert(dynamic.k == 5)
    assert(dynamic.iteration == 0)
    assert(dynamic.centroids.size == 5)
    dynamic.runToConvergence()
    assert(dynamic.isConverged)
    assert(dynamic.groupCounts.sum == 36)
  }

  test("blank preset supports safe empty stepping, click-added points, and reset") {
    val pg = ClusterPlayground(k = 2, preset = "blank", seed = 42L)
    assert(pg.points.isEmpty)
    assert(pg.centroids.isEmpty)
    assert(!pg.step())
    assert(pg.runToConvergence() == 0)
    assert(pg.averageSpread == 0.0)

    // Drop two well-separated clusters manually.
    val leftCloud = Seq((0.18, 0.20), (0.22, 0.24), (0.16, 0.25), (0.24, 0.18))
    val rightCloud = Seq((0.78, 0.80), (0.82, 0.76), (0.84, 0.84), (0.76, 0.82))
    (leftCloud ++ rightCloud).foreach { case (x, y) => pg.addPoint(x, y) }

    assert(pg.points.size == 8)
    assert(pg.centroids.size == 2)
    pg.runToConvergence()
    assert(pg.isConverged)
    assert(pg.groupCounts.sorted == Vector(4, 4))

    val leftLabels = pg.assignments.take(4).distinct
    val rightLabels = pg.assignments.drop(4).distinct
    assert(leftLabels.size == 1 && rightLabels.size == 1 && leftLabels.head != rightLabels.head)

    pg.reset()
    assert(pg.points.isEmpty)
    assert(pg.centroids.isEmpty)
    assert(pg.iteration == 0)
  }

  test("rings preset demonstrates radial slicing with k = 2") {
    val pg = ClusterPlayground(k = 2, preset = "rings", seed = 42L)
    assert(pg.points.size == 60)

    val center = Point2D(0.5, 0.5)
    def radius(p: Point2D): Double = math.hypot(p.x - center.x, p.y - center.y)

    val innerIndices = pg.points.indices.filter(i => radius(pg.points(i)) < 0.22)
    val outerIndices = pg.points.indices.filter(i => radius(pg.points(i)) > 0.30)
    assert(innerIndices.size == 24)
    assert(outerIndices.size == 36)

    pg.runToConvergence()
    assert(pg.isConverged)

    // K-Means splits concentric rings radially ("like a pizza"), so both groups mix inner & outer points.
    for (cluster <- 0 until 2) {
      val innerInCluster = innerIndices.count(pg.assignments(_) == cluster)
      val outerInCluster = outerIndices.count(pg.assignments(_) == cluster)
      assert(innerInCluster > 0, s"Group ${cluster + 1} should contain inner-circle points (radial slice)")
      assert(outerInCluster > 0, s"Group ${cluster + 1} should contain outer-ring points (radial slice)")
    }
  }

  test("invalid k and preset arguments are rejected") {
    assertThrows[IllegalArgumentException](ClusterPlayground(k = 0))
    assertThrows[IllegalArgumentException](ClusterPlayground(k = 9))
    assertThrows[IllegalArgumentException](ClusterPlayground(k = 3, preset = "unknown-map"))
  }
}
