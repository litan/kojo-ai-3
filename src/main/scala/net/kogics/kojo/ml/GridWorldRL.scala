package net.kogics.kojo.ml

import java.util.Random
import scala.collection.mutable.{ArrayBuffer, Queue}

sealed trait CellType {
  def code: Char
  def label: String
}

object CellType {
  case object Start extends CellType { val code = 'S'; val label = "Start" }
  case object Goal  extends CellType { val code = 'G'; val label = "Treasure" }
  case object Open  extends CellType { val code = '.'; val label = "Open" }
  case object Trap  extends CellType { val code = 'T'; val label = "Puddle" }
  case object Wall  extends CellType { val code = '#'; val label = "Wall" }

  def fromCode(ch: Char): CellType = ch match {
    case 'S' => Start
    case 'G' => Goal
    case '.' => Open
    case 'T' => Trap
    case '#' => Wall
    case other => throw new IllegalArgumentException(s"Unknown cell code: '$other'")
  }
}

sealed trait RLAction {
  def index: Int
  def dr: Int
  def dc: Int
  def symbol: String
  def label: String
}

object RLAction {
  case object Up    extends RLAction { val index = 0; val dr = -1; val dc =  0; val symbol = "↑"; val label = "Up" }
  case object Right extends RLAction { val index = 1; val dr =  0; val dc =  1; val symbol = "→"; val label = "Right" }
  case object Down  extends RLAction { val index = 2; val dr =  1; val dc =  0; val symbol = "↓"; val label = "Down" }
  case object Left  extends RLAction { val index = 3; val dr =  0; val dc = -1; val symbol = "←"; val label = "Left" }

  val all: Vector[RLAction] = Vector(Up, Right, Down, Left)
}

final case class RLStep(
    row: Int,
    col: Int,
    action: RLAction,
    nextRow: Int,
    nextCol: Int,
    reward: Double,
    totalReward: Double,
    bumpedWall: Boolean,
    hitTrap: Boolean,
    reachedGoal: Boolean,
    explored: Boolean
)

final case class EpisodeTrace(
    episode: Int,
    steps: Vector[RLStep],
    totalReward: Double,
    reachedGoal: Boolean,
    wallBumps: Int,
    trapHits: Int,
    exploratorySteps: Int
) {
  def visitedCells: Set[(Int, Int)] =
    steps.flatMap(s => Seq((s.row, s.col), (s.nextRow, s.nextCol))).toSet
}

/** Pure-Scala 5x5 tabular Q-learning engine. */
final class GridWorldRL(
    val mapName: String = "treasure",
    val puddlePenalty: Int = -10,
    val wallPenalty: Int = GridWorldRL.DefaultWallPenalty,
    val exploreChance: Double = 0.25,
    val seed: Long = 42L,
    val alpha: Double = 0.2,
    val gamma: Double = 0.9
) {
  require(GridWorldRL.MapNames.contains(mapName),
    s"Unknown map '$mapName'. Expected one of: ${GridWorldRL.MapNames.toSeq.sorted.mkString(", ")}")
  require(java.lang.Double.isFinite(exploreChance) && exploreChance >= 0.0 && exploreChance <= 1.0,
    s"exploreChance must be in [0.0, 1.0], got $exploreChance")
  require(java.lang.Double.isFinite(alpha) && alpha > 0.0 && alpha <= 1.0,
    s"alpha must be in (0.0, 1.0], got $alpha")
  require(java.lang.Double.isFinite(gamma) && gamma >= 0.0 && gamma <= 1.0,
    s"gamma must be in [0.0, 1.0], got $gamma")

  val rows: Int = GridWorldRL.GridSize
  val cols: Int = GridWorldRL.GridSize
  val stepReward: Double = GridWorldRL.StepPenalty
  val wallReward: Double = wallPenalty.toDouble
  val goalReward: Double = GridWorldRL.GoalReward

  private val grid: Array[Array[CellType]] = GridWorldRL.buildMap(mapName)
  private val qTable: Array[Array[Array[Double]]] = Array.fill(rows, cols, RLAction.all.size)(0.0)
  private var rng: Random = new Random(seed)
  private var _episodesCompleted: Int = 0

  val startPos: (Int, Int) = findSingle(CellType.Start)
  val goalPos: (Int, Int) = findSingle(CellType.Goal)

  private var _stepPos: (Int, Int) = startPos
  private var _stepCount: Int = 0
  private var _stepTotalReward: Double = 0.0
  private var _stepEpisodeDone: Boolean = false

  private def findSingle(target: CellType): (Int, Int) = {
    val matches = for {
      r <- 0 until rows
      c <- 0 until cols
      if grid(r)(c) == target
    } yield (r, c)
    require(matches.size == 1, s"Map '$mapName' must have exactly one ${target.label} cell")
    matches.head
  }

  private def checkBounds(r: Int, c: Int): Unit = {
    require(r >= 0 && r < rows && c >= 0 && c < cols,
      s"Cell ($r, $c) is outside the ${rows}x$cols grid")
  }

  def episodesCompleted: Int = _episodesCompleted
  def currentPos: (Int, Int) = _stepPos
  def currentEpisodeSteps: Int = _stepCount
  def isEpisodeInProgress: Boolean = _stepCount > 0 && !_stepEpisodeDone

  /** Resets any in-progress single-step episode back to startPos without clearing Q-values. */
  def resetStepEpisode(): Unit = {
    _stepPos = startPos
    _stepCount = 0
    _stepTotalReward = 0.0
    _stepEpisodeDone = false
  }

  def cellAt(r: Int, c: Int): CellType = {
    checkBounds(r, c)
    grid(r)(c)
  }

  def qValues(r: Int, c: Int): Array[Double] = {
    checkBounds(r, c)
    qTable(r)(c).clone()
  }

  def maxQ(r: Int, c: Int): Double = {
    checkBounds(r, c)
    val qs = qTable(r)(c)
    var best = qs(0)
    var i = 1
    while (i < qs.length) {
      if (qs(i) > best) best = qs(i)
      i += 1
    }
    best
  }

  /** Returns the learned greedy action for (r, c), or None if unlearned, Wall, or Goal. */
  def bestAction(r: Int, c: Int): Option[RLAction] = {
    checkBounds(r, c)
    grid(r)(c) match {
      case CellType.Wall | CellType.Goal => None
      case _ =>
        val qs = qTable(r)(c)
        var maxV = qs(0)
        var minV = qs(0)
        var bestIdx = 0
        var i = 1
        while (i < qs.length) {
          if (qs(i) > maxV) {
            maxV = qs(i)
            bestIdx = i
          }
          if (qs(i) < minV) minV = qs(i)
          i += 1
        }
        if (maxV - minV <= 1e-12) None else Some(RLAction.all(bestIdx))
    }
  }

  private def chooseAction(r: Int, c: Int, explore: Boolean): (RLAction, Boolean) = {
    if (explore && rng.nextDouble() < exploreChance) {
      (RLAction.all(rng.nextInt(RLAction.all.size)), true)
    } else {
      val qs = qTable(r)(c)
      var bestVal = qs(0)
      var i = 1
      while (i < qs.length) {
        if (qs(i) > bestVal) bestVal = qs(i)
        i += 1
      }
      val tied = ArrayBuffer.empty[Int]
      var j = 0
      while (j < qs.length) {
        if (math.abs(qs(j) - bestVal) <= 1e-12) tied += j
        j += 1
      }
      val chosenIdx = if (explore && tied.size > 1) tied(rng.nextInt(tied.size)) else tied.head
      (RLAction.all(chosenIdx), false)
    }
  }

  private def executeStep(
      r: Int,
      c: Int,
      prevTotalReward: Double,
      explore: Boolean,
      learn: Boolean
  ): RLStep = {
    val (action, explored) = chooseAction(r, c, explore)
    val nr = r + action.dr
    val nc = c + action.dc
    val bumped = nr < 0 || nr >= rows || nc < 0 || nc >= cols || grid(nr)(nc) == CellType.Wall
    val (nextR, nextC) = if (bumped) (r, c) else (nr, nc)
    val landedCell = grid(nextR)(nextC)
    val hitTrap = !bumped && landedCell == CellType.Trap
    val done = !bumped && landedCell == CellType.Goal
    val reward =
      if (bumped) wallReward
      else landedCell match {
        case CellType.Goal => goalReward
        case CellType.Trap => puddlePenalty.toDouble
        case _             => stepReward
      }

    if (learn) {
      val currentQ = qTable(r)(c)(action.index)
      val target = if (done) reward else reward + gamma * maxQ(nextR, nextC)
      qTable(r)(c)(action.index) = currentQ + alpha * (target - currentQ)
    }

    RLStep(
      row = r,
      col = c,
      action = action,
      nextRow = nextR,
      nextCol = nextC,
      reward = reward,
      totalReward = prevTotalReward + reward,
      bumpedWall = bumped,
      hitTrap = hitTrap,
      reachedGoal = done,
      explored = explored
    )
  }

  private def runEpisode(explore: Boolean, learn: Boolean, maxSteps: Int): EpisodeTrace = {
    require(maxSteps > 0, "maxSteps must be positive")
    var (r, c) = startPos
    val trace = ArrayBuffer.empty[RLStep]
    var totalReward = 0.0
    var wallBumps = 0
    var trapHits = 0
    var exploratorySteps = 0
    var reachedGoal = false
    var stepCount = 0

    while (!reachedGoal && stepCount < maxSteps) {
      val st = executeStep(r, c, totalReward, explore, learn)
      totalReward = st.totalReward
      if (st.bumpedWall) wallBumps += 1
      if (st.hitTrap) trapHits += 1
      if (st.explored) exploratorySteps += 1
      reachedGoal = st.reachedGoal

      trace += st

      r = st.nextRow
      c = st.nextCol
      stepCount += 1
    }

    if (learn) _episodesCompleted += 1

    EpisodeTrace(
      episode = _episodesCompleted,
      steps = trace.toVector,
      totalReward = totalReward,
      reachedGoal = reachedGoal,
      wallBumps = wallBumps,
      trapHits = trapHits,
      exploratorySteps = exploratorySteps
    )
  }

  /** Runs a single move of an interactive episode, updating the Q-table when learn = true.
    * Starts a fresh episode from startPos when no episode is active or the previous one finished.
    */
  def stepMove(
      explore: Boolean = true,
      learn: Boolean = true,
      maxSteps: Int = GridWorldRL.DefaultMaxSteps
  ): RLStep = {
    require(maxSteps > 0, "maxSteps must be positive")
    if (_stepEpisodeDone || _stepCount >= maxSteps) {
      resetStepEpisode()
    }
    val (r, c) = _stepPos
    val st = executeStep(r, c, _stepTotalReward, explore, learn)
    _stepPos = (st.nextRow, st.nextCol)
    _stepTotalReward = st.totalReward
    _stepCount += 1
    if (st.reachedGoal || _stepCount >= maxSteps) {
      _stepEpisodeDone = true
      if (learn) _episodesCompleted += 1
    }
    st
  }

  /** Runs a single episode. Updates the Q-table when learn = true (default). */
  def stepEpisode(explore: Boolean = true, maxSteps: Int = GridWorldRL.DefaultMaxSteps): EpisodeTrace = {
    resetStepEpisode()
    runEpisode(explore = explore, learn = true, maxSteps = maxSteps)
  }

  /** Runs n training episodes using epsilon-greedy exploration and tabular Q-learning updates. */
  def trainEpisodes(n: Int, maxSteps: Int = GridWorldRL.DefaultMaxSteps): Vector[EpisodeTrace] = {
    require(n >= 0, "Episode count must be non-negative")
    resetStepEpisode()
    Vector.fill(n)(runEpisode(explore = true, learn = true, maxSteps = maxSteps))
  }

  /** Evaluates the current greedy policy (explore = 0) without mutating Q-values. */
  def greedyPath(maxSteps: Int = GridWorldRL.DefaultGreedyMaxSteps): EpisodeTrace =
    runEpisode(explore = false, learn = false, maxSteps = maxSteps)

  /** Returns true if at least one walkable (non-Wall) path connects startPos to goalPos.
    * Puddles (Trap) are walkable at a negative reward cost.
    */
  def hasPathToGoal: Boolean = {
    val visited = Array.ofDim[Boolean](rows, cols)
    val q = Queue[(Int, Int)](startPos)
    visited(startPos._1)(startPos._2) = true
    while (q.nonEmpty) {
      val (r, c) = q.dequeue()
      if ((r, c) == goalPos) return true
      var i = 0
      while (i < RLAction.all.size) {
        val a = RLAction.all(i)
        val nr = r + a.dr
        val nc = c + a.dc
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !visited(nr)(nc) && grid(nr)(nc) != CellType.Wall) {
          visited(nr)(nc) = true
          q.enqueue((nr, nc))
        }
        i += 1
      }
    }
    false
  }

  /** Cycles Open -> Wall -> Trap -> Open without altering learned Q-values (Start/Goal unchanged). */
  def toggleCell(r: Int, c: Int): CellType = {
    checkBounds(r, c)
    val next = grid(r)(c) match {
      case CellType.Start => CellType.Start
      case CellType.Goal  => CellType.Goal
      case CellType.Open  => CellType.Wall
      case CellType.Wall  => CellType.Trap
      case CellType.Trap  => CellType.Open
    }
    grid(r)(c) = next
    if (next == CellType.Wall && _stepPos == (r, c)) {
      resetStepEpisode()
    }
    next
  }

  /** Clears learned Q-values and episode counter while keeping any toggled walls/traps. */
  def resetBrain(): Unit = {
    var r = 0
    while (r < rows) {
      var c = 0
      while (c < cols) {
        var a = 0
        while (a < RLAction.all.size) {
          qTable(r)(c)(a) = 0.0
          a += 1
        }
        c += 1
      }
      r += 1
    }
    _episodesCompleted = 0
    rng = new Random(seed)
    resetStepEpisode()
  }

  /** Restores the original map layout and resets the Q-table. */
  def resetAll(): Unit = {
    val fresh = GridWorldRL.buildMap(mapName)
    var r = 0
    while (r < rows) {
      var c = 0
      while (c < cols) {
        grid(r)(c) = fresh(r)(c)
        c += 1
      }
      r += 1
    }
    resetBrain()
  }
}

object GridWorldRL {
  val GridSize: Int = 5
  val StepPenalty: Double = -1.0
  val DefaultWallPenalty: Int = -3
  val GoalReward: Double = 10.0
  val DefaultMaxSteps: Int = 50
  val DefaultGreedyMaxSteps: Int = 40

  private val Layouts: Map[String, Vector[String]] = Map(
    // Start (0,0), Goal (4,4), 3 walls (#), 3 traps/puddles (T)
    "treasure" -> Vector(
      "S....",
      ".#T#.",
      "...T.",
      ".T#..",
      "....G"
    ),
    // 4-step shortcut across puddle (2,2) vs. 8-step safe detour along row 0
    "bridge" -> Vector(
      ".....",
      ".###.",
      "S.T.G",
      "#####",
      "....."
    ),
    // Two competing corridors separated by a central wall block (left has puddle, right is safe)
    "detour" -> Vector(
      "S....",
      ".###.",
      "T###.",
      ".###.",
      "....G"
    )
  )

  val MapNames: Set[String] = Layouts.keySet

  private[ml] def buildMap(mapName: String): Array[Array[CellType]] = {
    val rows = Layouts.getOrElse(
      mapName,
      throw new IllegalArgumentException(
        s"Unknown map '$mapName'. Expected one of: ${MapNames.toSeq.sorted.mkString(", ")}"
      )
    )
    rows.map(line => line.toCharArray.map(CellType.fromCode)).toArray
  }

  def apply(
      mapName: String = "treasure",
      puddlePenalty: Int = -10,
      wallPenalty: Int = DefaultWallPenalty,
      exploreChance: Double = 0.25,
      seed: Long = 42L,
      alpha: Double = 0.2,
      gamma: Double = 0.9
  ): GridWorldRL =
    new GridWorldRL(mapName, puddlePenalty, wallPenalty, exploreChance, seed, alpha, gamma)
}
