package net.kogics.kojo.ml

import java.util.Random

final case class Point2D(x: Double, y: Double)

final case class ClusterSnapshot(
    points: Vector[Point2D],
    assignments: Vector[Int],
    centroids: Vector[Point2D],
    iteration: Int,
    converged: Boolean,
    phase: String,
    groupCounts: Vector[Int],
    averageSpread: Double,
    k: Int,
    preset: String,
    seed: Long
)

/** Stateful step-by-step 2D K-Means engine for Grade 6 Lab 02 (Unsupervised Learning). */
final class ClusterPlayground(
    initialK: Int = 3,
    val preset: String = "mystery-leaves",
    initialSeed: Long = 42L
) {
  require(initialK >= 1 && initialK <= ClusterPlayground.MaxK,
    s"k must be between 1 and ${ClusterPlayground.MaxK}, got $initialK")
  require(ClusterPlayground.Presets.contains(preset),
    s"Unknown preset '$preset'. Expected one of: ${ClusterPlayground.Presets.toSeq.sorted.mkString(", ")}")

  private var _k: Int = initialK
  private var _seed: Long = initialSeed
  private var _points: Vector[Point2D] = ClusterPlayground.presetPoints(preset)
  private var _assignments: Vector[Int] = Vector.fill(_points.size)(-1)
  private var _centroids: Vector[Point2D] = ClusterPlayground.sampleInitialCentroids(_points, _k, _seed)
  private var _iteration: Int = 0
  private var _converged: Boolean = false
  private var _phase: String = "Ready"
  private var _lastAssignChanged: Boolean = true

  def k: Int = _k
  def currentSeed: Long = _seed
  def points: Vector[Point2D] = _points
  def assignments: Vector[Int] = _assignments
  def centroids: Vector[Point2D] = _centroids
  def iteration: Int = _iteration
  def isConverged: Boolean = _converged
  def phase: String = _phase

  def groupCounts: Vector[Int] = {
    val counts = Array.fill(_k)(0)
    _assignments.foreach { idx =>
      if (idx >= 0 && idx < counts.length) counts(idx) += 1
    }
    counts.toVector
  }

  def averageSpread: Double = {
    var sum = 0.0
    var count = 0
    var i = 0
    while (i < _points.size) {
      val c = _assignments(i)
      if (c >= 0 && c < _centroids.size) {
        val p = _points(i)
        val ctr = _centroids(c)
        sum += math.hypot(p.x - ctr.x, p.y - ctr.y)
        count += 1
      }
      i += 1
    }
    if (count == 0) 0.0 else sum / count
  }

  def snapshot: ClusterSnapshot = ClusterSnapshot(
    points = _points,
    assignments = _assignments,
    centroids = _centroids,
    iteration = _iteration,
    converged = _converged,
    phase = _phase,
    groupCounts = groupCounts,
    averageSpread = averageSpread,
    k = _k,
    preset = preset,
    seed = _seed
  )

  private def ensureCentroids(): Unit = {
    val targetCount = math.min(_k, _points.distinct.size)
    if (_centroids.size < targetCount) {
      if (_iteration == 0) {
        _centroids = ClusterPlayground.sampleInitialCentroids(_points, _k, _seed)
      } else {
        val existing = _centroids.toSet
        val extras = _points.distinct.filterNot(existing).take(targetCount - _centroids.size)
        _centroids = _centroids ++ extras
      }
    }
  }

  private def sqDist(a: Point2D, b: Point2D): Double = {
    val dx = a.x - b.x
    val dy = a.y - b.y
    dx * dx + dy * dy
  }

  private def nearestCentroid(p: Point2D): Int = {
    var bestIdx = 0
    var bestDist = Double.PositiveInfinity
    var c = 0
    while (c < _centroids.size) {
      val d = sqDist(p, _centroids(c))
      if (d < bestDist) {
        bestDist = d
        bestIdx = c
      }
      c += 1
    }
    bestIdx
  }

  /** Assigns every point to its nearest centroid. Returns true if any assignment changed. */
  def assignStep(): Boolean = {
    ensureCentroids()
    if (_points.isEmpty || _centroids.isEmpty) {
      _lastAssignChanged = false
      false
    } else {
      val next = _points.map(nearestCentroid)
      val changed = next != _assignments
      _assignments = next
      _lastAssignChanged = changed
      _phase = "Assigned"
      changed
    }
  }

  /** Moves every centroid to the mean of its assigned points. Returns true if any centroid moved. */
  def recenterStep(): Boolean = {
    ensureCentroids()
    if (_points.isEmpty || _centroids.isEmpty) {
      false
    } else {
      if (_assignments.exists(_ < 0)) assignStep()
      val updated = Vector.tabulate(_centroids.size) { c =>
        var sumX = 0.0
        var sumY = 0.0
        var count = 0
        var i = 0
        while (i < _points.size) {
          if (_assignments(i) == c) {
            sumX += _points(i).x
            sumY += _points(i).y
            count += 1
          }
          i += 1
        }
        if (count > 0) {
          Point2D(sumX / count, sumY / count)
        } else {
          // Rescue an empty cluster using the point farthest from its assigned centroid.
          val farthestIdx = _points.indices.maxBy { idx =>
            val assigned = _assignments(idx)
            sqDist(_points(idx), _centroids(assigned))
          }
          _points(farthestIdx)
        }
      }
      val maxMove = _centroids.zip(updated).map { case (oldC, newC) =>
        math.hypot(oldC.x - newC.x, oldC.y - newC.y)
      }.max
      val moved = maxMove > 1e-9
      _centroids = updated
      _iteration += 1
      _converged = !moved && !_lastAssignChanged
      _phase = if (_converged) "Converged" else "Recentered"
      moved
    }
  }

  /** Runs one full K-Means iteration (assign + recenter). Returns true if state changed. */
  def step(): Boolean = {
    if (_points.isEmpty || _converged) {
      false
    } else {
      val assignedChanged = assignStep()
      val moved = recenterStep()
      if (!assignedChanged && !moved) {
        _converged = true
        _phase = "Converged"
      }
      assignedChanged || moved
    }
  }

  /** Runs steps until convergence or maxIters. Returns the number of steps executed. */
  def runToConvergence(maxIters: Int = 100): Int = {
    require(maxIters > 0, "maxIters must be positive")
    if (_points.isEmpty) 0
    else {
      var executed = 0
      while (!_converged && executed < maxIters) {
        step()
        executed += 1
      }
      executed
    }
  }

  /** Re-initializes centroids from current points using a new seed. */
  def reseed(newSeed: Long): Unit = {
    _seed = newSeed
    _iteration = 0
    _converged = false
    _phase = "Ready"
    _lastAssignChanged = true
    _assignments = Vector.fill(_points.size)(-1)
    _centroids = ClusterPlayground.sampleInitialCentroids(_points, _k, _seed)
  }

  /** Updates k and re-initializes centroids from current points. */
  def setK(newK: Int): Unit = {
    require(newK >= 1 && newK <= ClusterPlayground.MaxK,
      s"k must be between 1 and ${ClusterPlayground.MaxK}, got $newK")
    _k = newK
    reseed(_seed)
  }

  /** Adds a new unlabelled point in normalized [0, 1] x [0, 1] space. */
  def addPoint(x: Double, y: Double): Unit = {
    require(java.lang.Double.isFinite(x) && java.lang.Double.isFinite(y), "Point coordinates must be finite")
    val clamped = Point2D(
      math.max(0.02, math.min(0.98, x)),
      math.max(0.02, math.min(0.98, y))
    )
    _points = _points :+ clamped
    _assignments = _assignments :+ -1
    _converged = false
    _lastAssignChanged = true
    if (_phase == "Converged") _phase = "Ready"
    ensureCentroids()
  }

  /** Restores the original preset points, initial k, and initial seed. */
  def reset(): Unit = {
    _k = initialK
    _seed = initialSeed
    _points = ClusterPlayground.presetPoints(preset)
    _assignments = Vector.fill(_points.size)(-1)
    _centroids = ClusterPlayground.sampleInitialCentroids(_points, _k, _seed)
    _iteration = 0
    _converged = false
    _phase = "Ready"
    _lastAssignChanged = true
  }
}

object ClusterPlayground {
  val MaxK: Int = 8
  val Presets: Set[String] = Set("mystery-leaves", "rings", "blank")

  // Unlabelled (Length_mm, Width_mm) geometry matching garden-leaves.csv (36 leaves, 3 natural groups).
  private val RawMysteryLeaves: Vector[(Double, Double)] = Vector(
    (20.4, 19.6), (12.1, 10.7), (9.2, 14.6),  (14.2, 11.9), (14.4, 12.3), (13.8, 12.2),
    (15.9, 11.9), (13.5, 13.0), (14.7, 11.6), (15.2, 13.0), (12.0, 12.8), (15.2, 9.3),
    (22.1, 20.8), (22.3, 19.8), (22.6, 21.3), (29.4, 22.7), (27.4, 19.9), (26.3, 26.9),
    (25.6, 21.1), (25.1, 25.2), (25.3, 23.9), (25.9, 24.3), (23.7, 25.1), (27.8, 26.0),
    (36.4, 13.5), (42.0, 11.2), (39.8, 12.6), (40.6, 13.8), (41.1, 15.4), (38.4, 14.5),
    (38.0, 15.4), (38.3, 11.4), (37.5, 16.2), (39.9, 13.9), (37.1, 10.6), (39.2, 13.9)
  )

  private def normalizePoints(raw: Vector[(Double, Double)]): Vector[Point2D] = {
    val xs = raw.map(_._1)
    val ys = raw.map(_._2)
    val minX = xs.min
    val spanX = math.max(1e-9, xs.max - minX)
    val minY = ys.min
    val spanY = math.max(1e-9, ys.max - minY)
    raw.map { case (x, y) =>
      Point2D(
        0.08 + 0.84 * (x - minX) / spanX,
        0.08 + 0.84 * (y - minY) / spanY
      )
    }
  }

  private val RingsPoints: Vector[Point2D] = {
    val inner = Vector.tabulate(24) { i =>
      val angle = 2.0 * math.Pi * i / 24.0
      val radius = 0.115 + 0.015 * math.sin(i * 1.7)
      Point2D(0.5 + radius * math.cos(angle), 0.5 + radius * math.sin(angle))
    }
    val outer = Vector.tabulate(36) { i =>
      val angle = 2.0 * math.Pi * i / 36.0 + 0.05
      val radius = 0.375 + 0.02 * math.cos(i * 1.3)
      Point2D(0.5 + radius * math.cos(angle), 0.5 + radius * math.sin(angle))
    }
    inner ++ outer
  }

  private val MysteryLeavesPoints: Vector[Point2D] = normalizePoints(RawMysteryLeaves)

  def presetPoints(preset: String): Vector[Point2D] = preset match {
    case "mystery-leaves" => MysteryLeavesPoints
    case "rings"          => RingsPoints
    case "blank"          => Vector.empty
    case other =>
      throw new IllegalArgumentException(
        s"Unknown preset '$other'. Expected one of: ${Presets.toSeq.sorted.mkString(", ")}"
      )
  }

  private[ml] def sampleInitialCentroids(points: Vector[Point2D], k: Int, seed: Long): Vector[Point2D] = {
    val distinct = points.distinct
    val count = math.min(k, distinct.size)
    if (count == 0) {
      Vector.empty
    } else {
      val rng = new Random(seed)
      val order = distinct.indices.toArray
      var i = order.length - 1
      while (i > 0) {
        val j = rng.nextInt(i + 1)
        val tmp = order(i)
        order(i) = order(j)
        order(j) = tmp
        i -= 1
      }
      Vector.tabulate(count)(idx => distinct(order(idx)))
    }
  }

  def apply(k: Int = 3, preset: String = "mystery-leaves", seed: Long = 42L): ClusterPlayground =
    new ClusterPlayground(k, preset, seed)
}
