// #include /app-ui.kojo
import java.awt.{Font => AwtFont}
import java.awt.font.FontRenderContext
import java.awt.geom.{AffineTransform, Path2D}
import net.kogics.kojo.ml.{CellType, EpisodeTrace, GridWorldRL, RLAction, RLStep}

object GridWorldRLApp {
    private val BgColor = Color(248, 250, 252)
    private val CardFill = Color(255, 255, 255)
    private val InkColor = Color(15, 23, 42)
    private val MutedColor = Color(100, 116, 139)
    private val BorderColor = Color(203, 213, 225)
    private val GridLineColor = Color(226, 232, 240)
    private val WallColor = Color(51, 65, 85)
    private val WallStripe = Color(71, 85, 105)
    private val GoalColor = Color(254, 240, 138)
    private val TrapColor = Color(199, 210, 254)
    private val StartColor = Color(224, 242, 254)
    private val Frc = new FontRenderContext(new AffineTransform(), true, true)

    private def lerp(a: Int, b: Int, t: Double): Int = {
        val clamped = math.max(0.0, math.min(1.0, t))
        math.round(a + (b - a) * clamped).toInt
    }

    private def valueTint(q: Double): Color = {
        if (q > 0.05) {
            val t = math.min(1.0, q / 10.0)
            Color(lerp(255, 134, t), lerp(255, 239, t), lerp(255, 172, t))
        } else if (q < -0.05) {
            val t = math.min(1.0, -q / 10.0)
            Color(lerp(255, 252, t), lerp(255, 165, t), lerp(255, 165, t))
        } else {
            CardFill
        }
    }

    private def makeFont(size: Int, bold: Boolean = false): AwtFont =
        new AwtFont("SansSerif", if (bold) AwtFont.BOLD else AwtFont.PLAIN, size)

    private def drawTextLeft(cd: CanvasDraw, text: String, x: Double, y: Double, size: Int, col: Color, bold: Boolean = false): Unit = {
        val f = makeFont(size, bold)
        cd.textFont(f)
        cd.stroke(col)
        cd.text(text, x, y)
    }

    private def drawTextCentered(cd: CanvasDraw, text: String, cx: Double, y: Double, size: Int, col: Color, bold: Boolean = false): Unit = {
        val f = makeFont(size, bold)
        val w = f.getStringBounds(text, Frc).getWidth
        cd.textFont(f)
        cd.stroke(col)
        cd.text(text, cx - w / 2.0, y)
    }

    private def actionAngleDegrees(action: RLAction): Double = action match {
        case RLAction.Right =>   0.0
        case RLAction.Up    =>  90.0
        case RLAction.Left  => 180.0
        case RLAction.Down  => -90.0
    }

    // Crisp vector arrow centered at (cx, cy) pointing in the action direction.
    private def drawArrow(cd: CanvasDraw, cx: Double, cy: Double, len: Double, action: RLAction, col: Color): Unit = {
        cd.pushMatrix()
        cd.translate(cx, cy)
        cd.rotateDegrees(actionAngleDegrees(action))
        val half = len / 2.0
        cd.noFill()
        cd.stroke(col)
        cd.strokeWeight(2.4)
        cd.strokeCap(cd.ROUND)
        cd.line(-half, 0.0, half - 3.0, 0.0)

        val head = new Path2D.Double()
        head.moveTo(half + 2.0, 0.0)
        head.lineTo(half - 6.0, 5.2)
        head.lineTo(half - 6.0, -5.2)
        head.closePath()
        cd.fill(col)
        cd.noStroke()
        cd.drawShape(head)
        cd.popMatrix()
    }

    private def drawStar(cd: CanvasDraw, cx: Double, cy: Double, outerR: Double, innerR: Double, fill: Color): Unit = {
        val path = new Path2D.Double()
        var i = 0
        while (i < 10) {
            val r = if (i % 2 == 0) outerR else innerR
            val angle = math.Pi / 2.0 + i * math.Pi / 5.0
            val px = cx + r * math.cos(angle)
            val py = cy + r * math.sin(angle)
            if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
            i += 1
        }
        path.closePath()
        cd.fill(fill)
        cd.stroke(Color(161, 98, 7))
        cd.strokeWeight(1.2)
        cd.drawShape(path)
    }

    private def drawTurtle(cd: CanvasDraw, cx: Double, cy: Double, facing: RLAction, bumped: Boolean): Unit = {
        val shellFill = Color(22, 163, 74)
        val shellDark = Color(20, 83, 45)
        val limbFill = Color(74, 222, 128)
        val haloColor = if (bumped) Color(239, 68, 68) else Color(250, 204, 21)

        cd.pushMatrix()
        cd.translate(cx, cy)

        // Selection / bump ring
        cd.noFill()
        cd.stroke(haloColor)
        cd.strokeWeight(2.8)
        cd.ellipse(0.0, 0.0, 42.0, 42.0)

        // Orient turtle along facing direction (0 deg = Right)
        cd.rotateDegrees(actionAngleDegrees(facing))

        // Feet
        cd.fill(limbFill)
        cd.stroke(shellDark)
        cd.strokeWeight(1.1)
        for ((fx, fy) <- Seq((-9.0, 10.0), (8.0, 10.0), (-9.0, -10.0), (8.0, -10.0))) {
            cd.ellipse(fx, fy, 7.0, 6.0)
        }
        // Tail
        cd.ellipse(-14.5, 0.0, 5.0, 3.5)
        // Head + eyes
        cd.ellipse(15.0, 0.0, 11.0, 10.0)
        cd.fill(InkColor)
        cd.noStroke()
        cd.ellipse(17.2, 2.4, 2.2, 2.2)
        cd.ellipse(17.2, -2.4, 2.2, 2.2)

        // Shell
        cd.fill(shellFill)
        cd.stroke(shellDark)
        cd.strokeWeight(1.8)
        cd.ellipse(0.0, 0.0, 25.0, 22.0)
        cd.noFill()
        cd.stroke(Color(134, 239, 172))
        cd.strokeWeight(1.1)
        cd.ellipse(0.0, 0.0, 13.0, 11.0)

        cd.popMatrix()
    }

    private def hStack(leftToRight: Seq[Picture], gap: Double = 8.0): Picture = {
        val spaced = leftToRight.flatMap(p => Seq(p, Picture.hgap(gap))).dropRight(1)
        picRowCentered(spaced)
    }

    def run(
        mapName: String = "treasure",
        episodes: Int = 10,
        puddlePenalty: Int = -10,
        wallPenalty: Int = -3,
        exploreChance: Double = 0.25,
        seed: Long = 42L
    ): Unit = {
        require(episodes > 0, s"episodes must be positive, got $episodes")
        cleari()
        originBottomLeft()
        disablePanAndZoom()

        val engine = GridWorldRL(
            mapName = mapName,
            puddlePenalty = puddlePenalty,
            wallPenalty = wallPenalty,
            exploreChance = exploreChance,
            seed = seed
        )

        val w = canvasBounds.width
        val h = canvasBounds.height
        val refW = 840.0
        val refH = 560.0
        val sc = math.min(1.25, math.min(w / refW, h / refH))
        val ox = (w - refW * sc) / 2.0
        val oy = (h - refH * sc) / 2.0

        val cellSize = 79.0
        val gridPx = cellSize * engine.cols
        val gridX = 48.0
        val gridY = 82.0

        val hudX = 472.0
        val hudY = 82.0
        val hudW = 320.0
        val hudH = gridPx

        @volatile var agentPos: (Int, Int) = engine.startPos
        @volatile var facing: RLAction = RLAction.Right
        @volatile var lastActionText: String = "—"
        @volatile var lastRewardOpt: Option[Double] = None
        @volatile var totalScore: Double = 0.0
        @volatile var lastBumped: Boolean = false
        @volatile var lastUpdatedCell: Option[(Int, Int)] = None
        @volatile var qUpdateNote: String = ""
        @volatile var modeLabel: String = "Ready"
        @volatile var statusNote: String = "Click Step, Watch, Train, or any tile"

        @volatile var playbackSteps: Vector[RLStep] = Vector.empty
        @volatile var playbackIdx: Int = 0
        @volatile var playbackGoalReached: Boolean = false
        @volatile var trainRemaining: Int = 0
        @volatile var lastTick: Double = epochTime
        @volatile var dirty: Boolean = true

        def resetHudToStart(newMode: String, note: String): Unit = {
            agentPos = engine.startPos
            facing = RLAction.Right
            lastActionText = "—"
            lastRewardOpt = None
            totalScore = 0.0
            lastBumped = false
            lastUpdatedCell = None
            qUpdateNote = ""
            modeLabel = newMode
            statusNote = note
        }

        def startPlayback(trace: EpisodeTrace, mode: String): Unit = {
            trainRemaining = 0
            playbackSteps = trace.steps
            playbackIdx = 0
            playbackGoalReached = trace.reachedGoal
            resetHudToStart(mode, s"Running ${trace.steps.size} steps...")
            lastTick = epochTime - 0.25
            dirty = true
        }

        def renderCanvas(cd: CanvasDraw): Unit = {
            cd.background(BgColor)
            cd.pushMatrix()
            cd.translate(ox, oy)
            cd.scale(sc)

            // Header
            drawTextCentered(cd, "Turtle Treasure Hunt — Reinforcement Learning", refW / 2.0, 524.0, 21, InkColor, bold = true)
            drawTextCentered(
                cd,
                s"Map: $mapName   |   Wall: $wallPenalty   |   Puddle: $puddlePenalty   |   Explore: ${(exploreChance * 100).toInt}%   |   Seed: $seed",
                refW / 2.0,
                499.0,
                13,
                MutedColor
            )

            // 5x5 Grid
            for (r <- 0 until engine.rows; c <- 0 until engine.cols) {
                val tx = gridX + c * cellSize
                val ty = gridY + (engine.rows - 1 - r) * cellSize
                val cx = tx + cellSize / 2.0
                val cy = ty + cellSize / 2.0
                val cell = engine.cellAt(r, c)
                val q = engine.maxQ(r, c)
                val best = engine.bestAction(r, c)

                val fill = cell match {
                    case CellType.Wall  => WallColor
                    case CellType.Goal  => GoalColor
                    case CellType.Trap  => TrapColor
                    case CellType.Start => StartColor
                    case CellType.Open  => valueTint(q)
                }

                cd.fill(fill)
                cd.stroke(BorderColor)
                cd.strokeWeight(1.5)
                cd.rect(tx, ty, cellSize, cellSize)

                cell match {
                    case CellType.Wall =>
                        cd.noFill()
                        cd.stroke(WallStripe)
                        cd.strokeWeight(1.2)
                        cd.line(tx + 8.0, ty + 8.0, tx + cellSize - 8.0, ty + cellSize - 8.0)
                        cd.line(tx + 8.0, ty + cellSize - 8.0, tx + cellSize - 8.0, ty + 8.0)
                        drawTextCentered(cd, "WALL", cx, cy - 5.0, 12, Color(226, 232, 240), bold = true)

                    case CellType.Goal =>
                        drawStar(cd, cx, cy + 12.0, outerR = 13.0, innerR = 5.8, fill = Color(250, 204, 21))
                        drawTextCentered(cd, "GOAL +10", cx, ty + 14.0, 11, Color(21, 128, 61), bold = true)

                    case CellType.Trap =>
                        cd.fill(Color(59, 130, 246, 135))
                        cd.stroke(Color(30, 64, 175, 190))
                        cd.strokeWeight(1.4)
                        cd.ellipse(cx, cy + 4.0, 48.0, 22.0)
                        drawTextCentered(cd, s"PUDDLE $puddlePenalty", cx, ty + 10.0, 10, Color(185, 28, 28), bold = true)
                        best.foreach(a => drawArrow(cd, cx, cy + 12.0, 18.0, a, Color(30, 58, 138)))

                    case CellType.Start =>
                        drawTextCentered(cd, "START", cx, ty + cellSize - 16.0, 10, Color(3, 105, 161), bold = true)
                        best.foreach(a => drawArrow(cd, cx, cy - 4.0, 22.0, a, Color(3, 105, 161)))

                    case CellType.Open =>
                        best match {
                            case Some(a) =>
                                drawArrow(cd, cx, cy + 6.0, 24.0, a, InkColor)
                                drawTextCentered(cd, f"$q%.1f", cx, ty + 10.0, 10, MutedColor)
                            case None =>
                                drawTextCentered(cd, s"($r,$c)", cx, cy - 4.0, 10, Color(148, 163, 184))
                        }
                }
            }

            // Crisp outer border around the 5x5 grid
            cd.noFill()
            cd.stroke(Color(148, 163, 184))
            cd.strokeWeight(2.0)
            cd.rect(gridX, gridY, gridPx, gridPx)

            // Learned greedy path trail (green when reaching goal; coral-red up to stall/wall when blocked)
            if (engine.episodesCompleted > 0) {
                def cellCenter(pos: (Int, Int)): (Double, Double) = (
                    gridX + pos._2 * cellSize + cellSize / 2.0,
                    gridY + (engine.rows - 1 - pos._1) * cellSize + cellSize / 2.0
                )
                val greedy = engine.greedyPath()
                if (greedy.reachedGoal && greedy.steps.nonEmpty) {
                    val pts = (engine.startPos +: greedy.steps.map(s => (s.nextRow, s.nextCol))).map(cellCenter)
                    cd.noFill()
                    cd.stroke(Color(16, 185, 129, 155))
                    cd.strokeWeight(6.0)
                    cd.strokeCap(cd.ROUND)
                    var i = 0
                    while (i < pts.size - 1) {
                        cd.line(pts(i)._1, pts(i)._2, pts(i + 1)._1, pts(i + 1)._2)
                        i += 1
                    }
                    cd.fill(Color(5, 150, 105, 175))
                    cd.noStroke()
                    pts.foreach { case (px, py) => cd.ellipse(px, py, 8.0, 8.0) }
                } else if (engine.bestAction(engine.startPos._1, engine.startPos._2).isDefined) {
                    val seen = scala.collection.mutable.HashSet[(Int, Int)](engine.startPos)
                    val pathCells = scala.collection.mutable.ArrayBuffer[(Int, Int)](engine.startPos)
                    var bumpHint: Option[((Int, Int), RLAction)] = None
                    var stop = false
                    var i = 0
                    while (i < greedy.steps.size && !stop) {
                        val st = greedy.steps(i)
                        if (st.bumpedWall) {
                            bumpHint = Some(((st.row, st.col), st.action))
                            stop = true
                        } else {
                            val nextPos = (st.nextRow, st.nextCol)
                            if (seen.contains(nextPos)) {
                                stop = true
                            } else {
                                seen += nextPos
                                pathCells += nextPos
                            }
                        }
                        i += 1
                    }
                    if (pathCells.size >= 2 || bumpHint.isDefined) {
                        val pts = pathCells.map(cellCenter)
                        cd.noFill()
                        cd.stroke(Color(239, 68, 68, 145))
                        cd.strokeWeight(5.0)
                        cd.strokeCap(cd.ROUND)
                        var k = 0
                        while (k < pts.size - 1) {
                            cd.line(pts(k)._1, pts(k)._2, pts(k + 1)._1, pts(k + 1)._2)
                            k += 1
                        }
                        bumpHint.foreach { case (pos, act) =>
                            val (bx0, by0) = cellCenter(pos)
                            val bx1 = bx0 + act.dc * (cellSize * 0.36)
                            val by1 = by0 - act.dr * (cellSize * 0.36)
                            cd.line(bx0, by0, bx1, by1)
                            cd.fill(Color(239, 68, 68, 200))
                            cd.noStroke()
                            cd.ellipse(bx1, by1, 10.0, 10.0)
                        }
                    }
                }
            }

            // Highlight the cell whose Q-value was updated by the last single-move step
            lastUpdatedCell.foreach { case (ur, uc) =>
                val utx = gridX + uc * cellSize
                val uty = gridY + (engine.rows - 1 - ur) * cellSize
                cd.noFill()
                cd.stroke(Color(37, 99, 235))
                cd.strokeWeight(2.5)
                cd.rect(utx + 2.0, uty + 2.0, cellSize - 4.0, cellSize - 4.0)
            }

            // Animated Turtle Agent
            val (ar, ac) = agentPos
            drawTurtle(
                cd,
                gridX + ac * cellSize + cellSize / 2.0,
                gridY + (engine.rows - 1 - ar) * cellSize + cellSize / 2.0,
                facing,
                lastBumped
            )

            // Right HUD panel
            cd.fill(CardFill)
            cd.stroke(BorderColor)
            cd.strokeWeight(1.5)
            cd.rect(hudX, hudY, hudW, hudH)

            cd.fill(Color(241, 245, 249))
            cd.noStroke()
            cd.rect(hudX + 1.0, hudY + hudH - 42.0, hudW - 2.0, 41.0)
            drawTextCentered(cd, "Live RL Loop HUD", hudX + hudW / 2.0, hudY + hudH - 27.0, 15, InkColor, bold = true)

            val lx = hudX + 18.0
            drawTextLeft(cd, s"Episodes Trained: ${engine.episodesCompleted}", lx, hudY + hudH - 72.0, 15, InkColor, bold = true)
            drawTextLeft(cd, s"Mode: $modeLabel", lx, hudY + hudH - 98.0, 13, Color(37, 99, 235), bold = true)

            // Highlighted State -> Action -> Reward card
            val boxY = hudY + 132.0
            val boxH = 148.0
            cd.fill(BgColor)
            cd.stroke(GridLineColor)
            cd.strokeWeight(1.2)
            cd.rect(hudX + 14.0, boxY, hudW - 28.0, boxH)

            val rewardStr = lastRewardOpt.map(r => if (r > 0) f"+$r%.0f" else f"$r%.0f").getOrElse("—")
            val rewardColor = lastRewardOpt match {
                case Some(r) if r > 0   => Color(21, 128, 61)
                case Some(r) if r <= -5 => Color(185, 28, 28)
                case _                  => InkColor
            }
            val scoreColor =
                if (totalScore > 0) Color(21, 128, 61)
                else if (totalScore < 0) Color(185, 28, 28)
                else InkColor

            val bx = hudX + 26.0
            drawTextLeft(cd, s"State: ($ar, $ac)", bx, boxY + 116.0, 15, InkColor, bold = true)
            drawTextLeft(cd, s"Action: $lastActionText", bx, boxY + 84.0, 15, InkColor, bold = true)
            drawTextLeft(cd, s"Last Reward: $rewardStr", bx, boxY + 52.0, 15, rewardColor, bold = true)
            drawTextLeft(cd, f"Total Score: $totalScore%.0f", bx, boxY + 20.0, 15, scoreColor, bold = true)

            val mapBlocked = !engine.hasPathToGoal
            val statusColor =
                if (mapBlocked || lastBumped || statusNote.startsWith("No open") || statusNote.startsWith("Map blocked"))
                    Color(185, 28, 28)
                else if (statusNote.startsWith("Reached") || statusNote.startsWith("Best path"))
                    Color(21, 128, 61)
                else
                    InkColor
            drawTextCentered(cd, statusNote, hudX + hudW / 2.0, hudY + 102.0, 12, statusColor, bold = true)
            if (mapBlocked) {
                drawTextCentered(cd, "Path to treasure is completely walled off!", hudX + hudW / 2.0, hudY + 78.0, 11, Color(185, 28, 28), bold = true)
            } else if (qUpdateNote.nonEmpty) {
                drawTextCentered(cd, qUpdateNote, hudX + hudW / 2.0, hudY + 78.0, 11, Color(37, 99, 235), bold = true)
            }

            cd.stroke(GridLineColor)
            cd.strokeWeight(1.0)
            cd.line(hudX + 14.0, hudY + 62.0, hudX + hudW - 14.0, hudY + 62.0)

            drawTextCentered(cd, "Click any tile: Open -> Wall -> Puddle", hudX + hudW / 2.0, hudY + 38.0, 11, MutedColor)
            drawTextCentered(cd, "(Map edits do not retrain the brain!)", hudX + hudW / 2.0, hudY + 18.0, 11, MutedColor)

            cd.popMatrix()
        }

        class GridWorldSketch {
            def setup(cd: CanvasDraw): Unit = {
                renderCanvas(cd)
                dirty = false
            }

            def drawLoop(cd: CanvasDraw): Unit = {
                val now = epochTime
                if (trainRemaining > 0) {
                    val tickInterval = if (episodes <= 15) 0.18 else 0.05
                    if (now - lastTick >= tickInterval) {
                        lastTick = now
                        val batch =
                            if (episodes <= 15) 1
                            else math.min(trainRemaining, math.max(1, episodes / 12))
                        engine.trainEpisodes(batch)
                        trainRemaining -= batch
                        if (trainRemaining == 0) {
                            val preview = engine.greedyPath()
                            val outcome =
                                if (!engine.hasPathToGoal) "Map blocked! Remove a wall to reach Goal"
                                else if (preview.reachedGoal) s"Best path: ${preview.steps.size} steps (score ${preview.totalReward.toInt})"
                                else s"Click Train (+$episodes) again to keep learning"
                            resetHudToStart("Trained", outcome)
                        } else {
                            statusNote = s"Training... ${engine.episodesCompleted} episodes"
                        }
                        dirty = true
                    }
                } else if (playbackIdx < playbackSteps.size) {
                    if (now - lastTick >= 0.22) {
                        lastTick = now
                        val st = playbackSteps(playbackIdx)
                        agentPos = (st.nextRow, st.nextCol)
                        facing = st.action
                        lastActionText = st.action.label
                        lastRewardOpt = Some(st.reward)
                        totalScore = st.totalReward
                        lastBumped = st.bumpedWall
                        statusNote =
                            if (st.reachedGoal) "Reached Treasure! (+10)"
                            else if (st.bumpedWall) s"Bumped into a wall! ($wallPenalty)"
                            else if (st.hitTrap) s"Stepped in puddle! ($puddlePenalty)"
                            else if (st.explored) "Exploring a random move"
                            else "Following best learned move"
                        playbackIdx += 1
                        if (playbackIdx >= playbackSteps.size && !playbackGoalReached) {
                            statusNote = "Stopped before treasure (blocked)"
                        }
                        dirty = true
                    }
                }

                if (dirty) {
                    dirty = false
                    renderCanvas(cd)
                }
            }
        }

        val sketchPic = Picture.fromSketch(new GridWorldSketch)
        sketchPic.onMouseClick { (mx, my) =>
            val lx = (mx - ox) / sc
            val ly = (my - oy) / sc
            if (lx >= gridX && lx < gridX + gridPx && ly >= gridY && ly < gridY + gridPx) {
                val c = ((lx - gridX) / cellSize).toInt
                val r = engine.rows - 1 - ((ly - gridY) / cellSize).toInt
                if (r >= 0 && r < engine.rows && c >= 0 && c < engine.cols) {
                    val before = engine.cellAt(r, c)
                    if (before != CellType.Start && before != CellType.Goal) {
                        playbackSteps = Vector.empty
                        playbackIdx = 0
                        trainRemaining = 0
                        lastUpdatedCell = None
                        qUpdateNote = ""
                        val updated = engine.toggleCell(r, c)
                        if (updated == CellType.Wall && agentPos == (r, c)) {
                            agentPos = engine.currentPos
                        }
                        if (!engine.hasPathToGoal) {
                            modeLabel = "Map Blocked"
                            statusNote = "No open path to treasure! Remove a wall"
                        } else {
                            modeLabel = "Map Edited"
                            statusNote = s"Tile ($r,$c) -> ${updated.label}"
                        }
                        dirty = true
                    }
                }
            }
        }

        val rawControls = hStack(Seq(
            AppUi.button("Step 1 Move", AppUi.ButtonStyles.primary, minWidth = 118) {
                playbackSteps = Vector.empty
                playbackIdx = 0
                trainRemaining = 0
                val fromPos = if (engine.isEpisodeInProgress) engine.currentPos else engine.startPos
                val prevQs = engine.qValues(fromPos._1, fromPos._2)
                val st = engine.stepMove(explore = true)
                val qBefore = prevQs(st.action.index)
                val qAfter = engine.qValues(st.row, st.col)(st.action.index)
                agentPos = (st.nextRow, st.nextCol)
                facing = st.action
                lastActionText = st.action.label
                lastRewardOpt = Some(st.reward)
                totalScore = st.totalReward
                lastBumped = st.bumpedWall
                lastUpdatedCell = Some((st.row, st.col))
                qUpdateNote = f"Q((${st.row},${st.col}), ${st.action.label}): $qBefore%.2f -> $qAfter%.2f"
                modeLabel =
                    if (st.reachedGoal || !engine.isEpisodeInProgress)
                        s"Step ${engine.currentEpisodeSteps} · Ep ${engine.episodesCompleted} Done"
                    else
                        s"Step ${engine.currentEpisodeSteps} (Ep ${engine.episodesCompleted + 1})"
                statusNote =
                    if (st.reachedGoal) "Reached Treasure! (+10)"
                    else if (!engine.isEpisodeInProgress) "Episode step limit reached"
                    else if (st.bumpedWall) s"Bumped into a wall! ($wallPenalty)"
                    else if (st.hitTrap) s"Stepped in puddle! ($puddlePenalty)"
                    else if (st.explored) "Exploring a random move"
                    else "Following best learned move"
                dirty = true
            },
            AppUi.button("Watch 1 Episode", AppUi.ButtonStyles.primary, minWidth = 144) {
                val trace = engine.stepEpisode(explore = true)
                startPlayback(trace, s"Episode ${trace.episode}")
            },
            AppUi.button(s"Train (+$episodes)", AppUi.ButtonStyles.success, minWidth = 114) {
                playbackSteps = Vector.empty
                playbackIdx = 0
                lastUpdatedCell = None
                qUpdateNote = ""
                if (!engine.hasPathToGoal) {
                    trainRemaining = 0
                    modeLabel = "Map Blocked"
                    statusNote = "No open path to treasure! Remove a wall"
                } else {
                    trainRemaining = episodes
                    modeLabel = "Training..."
                    statusNote = s"Learning $episodes episodes..."
                    lastTick = epochTime - 0.2
                }
                dirty = true
            },
            AppUi.button("Test Best Path", AppUi.ButtonStyles.primary, minWidth = 132) {
                val trace = engine.greedyPath()
                startPlayback(trace, "Best Path (Greedy)")
            },
            AppUi.button("Reset Brain", AppUi.ButtonStyles.neutral, minWidth = 110) {
                playbackSteps = Vector.empty
                playbackIdx = 0
                trainRemaining = 0
                engine.resetBrain()
                resetHudToStart("Brain Reset", "Q-values cleared; map kept")
                dirty = true
            },
            AppUi.button("Close", AppUi.ButtonStyles.danger, minWidth = 80) {
                stopAnimation()
            }
        ), gap = 6.0)
        val controls = if (sc < 1.0) rawControls.withScaling(sc) else rawControls

        val release = AppUi.own {
            playbackSteps = Vector.empty
            trainRemaining = 0
            controls.erase()
            sketchPic.erase()
        }
        onAnimationStop { release() }

        controls.invisible()
        controls.draw()
        val cb = controls.bounds
        controls.offset(
            ox + (refW * sc - cb.width) / 2.0 - cb.getMinX,
            oy + 18.0 * sc - cb.getMinY
        )
        controls.visible()
        sketchPic.draw()
    }
}
