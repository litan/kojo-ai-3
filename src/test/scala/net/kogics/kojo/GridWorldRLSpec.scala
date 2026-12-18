package net.kogics.kojo

import ml.{CellType, GridWorldRL}
import org.scalatest.funsuite.AnyFunSuite

class GridWorldRLSpec extends AnyFunSuite {

  test("treasure map converges to a safe positive-score path within 60 episodes") {
    val rl = GridWorldRL(mapName = "treasure", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)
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

  test("bridge map flips from safe detour at puddlePenalty = -10 to reward-hacking puddle shortcut at -1") {
    val cautious = GridWorldRL(mapName = "bridge", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)
    cautious.trainEpisodes(60)
    val safePath = cautious.greedyPath()

    assert(safePath.reachedGoal, "Safe policy should reach goal on bridge map")
    assert(safePath.trapHits == 0, s"At puddlePenalty = -10, agent must avoid the puddle (hits=${safePath.trapHits})")
    assert(safePath.wallBumps == 0)

    val hacker = GridWorldRL(mapName = "bridge", puddlePenalty = -1, exploreChance = 0.25, seed = 42L)
    hacker.trainEpisodes(60)
    val shortcutPath = hacker.greedyPath()

    assert(shortcutPath.reachedGoal, "Reward-hacking policy should reach goal on bridge map")
    assert(shortcutPath.trapHits >= 1, "At puddlePenalty = -1, agent should walk straight through the puddle")
    assert(shortcutPath.wallBumps == 0)
    assert(shortcutPath.steps.size < safePath.steps.size,
      s"Puddle shortcut (${shortcutPath.steps.size} steps) must be shorter than safe detour (${safePath.steps.size} steps)")
  }

  test("detour map reflects exploreChance differences and learns the safe corridor") {
    val cautious = GridWorldRL(mapName = "detour", puddlePenalty = -10, exploreChance = 0.05, seed = 42L)
    val curious = GridWorldRL(mapName = "detour", puddlePenalty = -10, exploreChance = 0.50, seed = 42L)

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
    val rl = GridWorldRL(mapName = "treasure", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)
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

  test("stepMove advances one transition at a time and matches stepEpisode identically") {
    val stepped = GridWorldRL(mapName = "treasure", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)
    val batched = GridWorldRL(mapName = "treasure", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)

    val expected = batched.stepEpisode(explore = true)
    assert(!stepped.isEpisodeInProgress)
    assert(stepped.currentPos == stepped.startPos)

    val collected = scala.collection.mutable.ArrayBuffer.empty[net.kogics.kojo.ml.RLStep]
    while (stepped.episodesCompleted == 0) {
      val st = stepped.stepMove(explore = true)
      collected += st
      if (stepped.episodesCompleted == 0) {
        assert(stepped.isEpisodeInProgress)
        assert(stepped.currentEpisodeSteps == collected.size)
        assert(stepped.currentPos == (st.nextRow, st.nextCol))
      }
    }

    assert(!stepped.isEpisodeInProgress)
    assert(stepped.episodesCompleted == 1)
    assert(collected.toVector == expected.steps)
    for (r <- 0 until stepped.rows; c <- 0 until stepped.cols) {
      assert(stepped.qValues(r, c).sameElements(batched.qValues(r, c)))
    }

    // Next stepMove starts a fresh episode from startPos.
    val nextEpFirst = stepped.stepMove(explore = true)
    assert((nextEpFirst.row, nextEpFirst.col) == stepped.startPos)
    assert(stepped.currentEpisodeSteps == 1)
    assert(stepped.isEpisodeInProgress)

    // Calling stepEpisode clears the in-progress single-step state cleanly.
    stepped.stepEpisode(explore = true)
    assert(!stepped.isEpisodeInProgress)
    assert(stepped.currentPos == stepped.startPos)
    assert(stepped.currentEpisodeSteps == 0)
  }

  test("stepMove respects maxSteps and learn = false") {
    val rl = GridWorldRL(mapName = "treasure", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)
    val s1 = rl.stepMove(explore = true, learn = false, maxSteps = 2)
    assert(rl.episodesCompleted == 0)
    assert(rl.qValues(s1.row, s1.col).forall(_ == 0.0))

    rl.stepMove(explore = true, learn = false, maxSteps = 2)
    assert(!rl.isEpisodeInProgress)
    assert(rl.episodesCompleted == 0)

    val s3 = rl.stepMove(explore = true, learn = true, maxSteps = 1)
    assert((s3.row, s3.col) == rl.startPos)
    assert(rl.episodesCompleted == 1)
    assert(rl.qValues(s3.row, s3.col)(s3.action.index) != 0.0)
  }

  test("wall bumps incur -3 penalty, hasPathToGoal detects blocked maps, and retraining finds a detour") {
    val rl = GridWorldRL(mapName = "treasure", puddlePenalty = -10, exploreChance = 0.25, seed = 42L)
    assert(rl.wallReward == -3.0)
    assert(rl.hasPathToGoal)

    // Wall off Start completely at (0,1) and (1,0)
    assert(rl.toggleCell(0, 1) == CellType.Wall)
    assert(rl.hasPathToGoal)
    assert(rl.toggleCell(1, 0) == CellType.Wall)
    assert(!rl.hasPathToGoal)

    // Every move from Start now bumps a wall and gets wallReward (-3.0)
    val bumpStep = rl.stepMove(explore = false, learn = false)
    assert(bumpStep.bumpedWall)
    assert(bumpStep.reward == -3.0)

    // Custom wallPenalty is respected
    val strictWalls = GridWorldRL(mapName = "treasure", puddlePenalty = -10, wallPenalty = -5, seed = 42L)
    assert(strictWalls.wallPenalty == -5)
    assert(strictWalls.wallReward == -5.0)
    strictWalls.toggleCell(0, 1)
    strictWalls.toggleCell(1, 0)
    val strictBump = strictWalls.stepMove(explore = false, learn = false)
    assert(strictBump.bumpedWall)
    assert(strictBump.reward == -5.0)

    // Cycling (0,1) from Wall -> Trap (Puddle) restores reachability because puddles are walkable
    assert(rl.toggleCell(0, 1) == CellType.Trap)
    assert(rl.hasPathToGoal)

    // Now test the student play loop: train -> block an open cell on the learned path -> retrain -> new detour
    rl.resetAll()
    rl.trainEpisodes(60)
    val original = rl.greedyPath()
    assert(original.reachedGoal)

    val blockCell = original.steps.map(s => (s.nextRow, s.nextCol)).find { case (r, c) =>
      (r, c) != rl.startPos && (r, c) != rl.goalPos && rl.cellAt(r, c) == CellType.Open
    }.getOrElse(fail("Expected an open intermediate cell on the learned path"))

    assert(rl.toggleCell(blockCell._1, blockCell._2) == CellType.Wall)
    assert(rl.hasPathToGoal)
    assert(!rl.greedyPath().reachedGoal)

    // Retrain without resetting the brain: agent adapts and discovers a new path avoiding the new wall
    rl.trainEpisodes(60)
    val adapted = rl.greedyPath()
    assert(adapted.reachedGoal, "Retrained agent should discover a new path around the added wall")
    assert(adapted.wallBumps == 0)
    assert(!adapted.visitedCells.contains(blockCell))
  }

  test("invalid map name and hyperparameters are rejected") {
    assertThrows[IllegalArgumentException](GridWorldRL(mapName = "labyrinth"))
    assertThrows[IllegalArgumentException](GridWorldRL(exploreChance = -0.1))
    assertThrows[IllegalArgumentException](GridWorldRL(exploreChance = 1.5))
    assertThrows[IllegalArgumentException](GridWorldRL(alpha = 0.0))
    assertThrows[IllegalArgumentException](GridWorldRL(gamma = 1.2))
    val rl = GridWorldRL()
    assertThrows[IllegalArgumentException](rl.stepMove(maxSteps = 0))
  }
}
