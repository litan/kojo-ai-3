package net.kogics.kojo

import ml.{CellType, GridWorldRL}
import org.scalatest.funsuite.AnyFunSuite

class GridWorldRLSpec extends AnyFunSuite {

  test("treasure map converges to a safe positive-score path within 60 episodes") {
    val rl = GridWorldRL(mapName = "treasure", trapPenalty = -10, exploreChance = 0.25, seed = 42L)
    assert(rl.startPos == (0, 0))
    assert(rl.goalPos == (4, 4))

    val cells = for (r <- 0 until rl.rows; c <- 0 until rl.cols) yield rl.cellAt(r, c)
    assert(cells.count(_ == CellType.Wall) == 3)
    assert(cells.count(_ == CellType.Trap) == 3)

    val first = rl.stepEpisode()
    assert(rl.episodesCompleted == 1)
    assert(first.steps.nonEmpty)

    rl.trainEpisodes(59)
    assert(rl.episodesCompleted == 60)

    val best = rl.greedyPath()
    assert(best.reachedGoal, "Trained agent should reach the treasure")
    assert(best.trapHits == 0, s"Trained agent should avoid all traps, hit ${best.trapHits}")
    assert(best.wallBumps == 0, s"Trained agent should not bump walls, bumped ${best.wallBumps}")
    assert(best.totalReward > 0.0, s"Optimal safe path should earn positive score, got ${best.totalReward}")
    assert(rl.bestAction(0, 0).isDefined)

    rl.resetBrain()
    assert(rl.episodesCompleted == 0)
    assert(rl.bestAction(0, 0).isEmpty)
  }

  test("bridge map flips from safe detour at trapPenalty = -10 to reward-hacking puddle shortcut at -1") {
    val cautious = GridWorldRL(mapName = "bridge", trapPenalty = -10, exploreChance = 0.25, seed = 42L)
    cautious.trainEpisodes(60)
    val safePath = cautious.greedyPath()

    assert(safePath.reachedGoal, "Safe policy should reach goal on bridge map")
    assert(safePath.trapHits == 0, s"At trapPenalty = -10, agent must avoid the puddle (hits=${safePath.trapHits})")
    assert(safePath.wallBumps == 0)

    val hacker = GridWorldRL(mapName = "bridge", trapPenalty = -1, exploreChance = 0.25, seed = 42L)
    hacker.trainEpisodes(60)
    val shortcutPath = hacker.greedyPath()

    assert(shortcutPath.reachedGoal, "Reward-hacking policy should reach goal on bridge map")
    assert(shortcutPath.trapHits >= 1, "At trapPenalty = -1, agent should walk straight through the puddle")
    assert(shortcutPath.wallBumps == 0)
    assert(shortcutPath.steps.size < safePath.steps.size,
      s"Puddle shortcut (${shortcutPath.steps.size} steps) must be shorter than safe detour (${safePath.steps.size} steps)")
  }

  test("detour map reflects exploreChance differences and learns the safe corridor") {
    val cautious = GridWorldRL(mapName = "detour", trapPenalty = -10, exploreChance = 0.05, seed = 42L)
    val curious = GridWorldRL(mapName = "detour", trapPenalty = -10, exploreChance = 0.50, seed = 42L)

    val cautiousTraces = cautious.trainEpisodes(60)
    val curiousTraces = curious.trainEpisodes(60)

    val cautiousExploratory = cautiousTraces.map(_.exploratorySteps).sum
    val curiousExploratory = curiousTraces.map(_.exploratorySteps).sum
    assert(curiousExploratory > cautiousExploratory * 2,
      s"exploreChance = 0.50 ($curiousExploratory) should explore much more than 0.05 ($cautiousExploratory)")

    val curiousVisited = curiousTraces.flatMap(_.visitedCells).toSet
    assert(curiousVisited.contains((2, 0)) && curiousVisited.contains((2, 4)),
      "Curious exploration should visit both the left and right corridors")

    val curiousBest = curious.greedyPath()
    assert(curiousBest.reachedGoal, "Trained detour agent should reach goal")
    assert(curiousBest.trapHits == 0, "Trained detour agent should take the safe right corridor")
    assert(curiousBest.totalReward > 0.0)
  }

  test("toggling a wall onto the trained path without retraining causes wall bumps") {
    val rl = GridWorldRL(mapName = "treasure", trapPenalty = -10, exploreChance = 0.25, seed = 42L)
    rl.trainEpisodes(60)
    val trained = rl.greedyPath()
    assert(trained.reachedGoal && trained.steps.size >= 4)

    // Pick an intermediate open square visited along the trained greedy path.
    val targetStep = trained.steps.find { st =>
      val pos = (st.nextRow, st.nextCol)
      pos != rl.startPos && pos != rl.goalPos && rl.cellAt(pos._1, pos._2) == CellType.Open
    }.getOrElse(fail("Expected an intermediate open cell on the learned path"))

    val (br, bc) = (targetStep.nextRow, targetStep.nextCol)
    assert(rl.toggleCell(br, bc) == CellType.Wall)
    assert(rl.cellAt(br, bc) == CellType.Wall)

    // Without retraining, the frozen greedy policy bumps into the newly placed wall.
    val blocked = rl.greedyPath()
    assert(!blocked.reachedGoal, "Blocking the trained path without retraining should prevent reaching the goal")
    assert(blocked.wallBumps > 0, "Frozen policy should bump repeatedly into the toggled wall")

    // Verify full toggle cycle Open -> Wall -> Trap -> Open and Start/Goal immutability.
    assert(rl.toggleCell(br, bc) == CellType.Trap)
    assert(rl.toggleCell(br, bc) == CellType.Open)
    assert(rl.toggleCell(0, 0) == CellType.Start)
    assert(rl.toggleCell(4, 4) == CellType.Goal)
  }

  test("invalid map name and hyperparameters are rejected") {
    assertThrows[IllegalArgumentException](GridWorldRL(mapName = "labyrinth"))
    assertThrows[IllegalArgumentException](GridWorldRL(exploreChance = -0.1))
    assertThrows[IllegalArgumentException](GridWorldRL(exploreChance = 1.5))
    assertThrows[IllegalArgumentException](GridWorldRL(alpha = 0.0))
    assertThrows[IllegalArgumentException](GridWorldRL(gamma = 1.2))
  }
}
