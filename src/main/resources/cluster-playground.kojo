// #include /app-ui.kojo
import java.awt.{Font => AwtFont}
import java.awt.font.FontRenderContext
import java.awt.geom.{AffineTransform, Path2D}
import net.kogics.kojo.ml.{ClusterPlayground, ClusterSnapshot}

object ClusterPlaygroundApp {
    private val GroupPalette: Vector[Color] = Vector(
        Color(14, 165, 233),  // Group 1: Sky Blue
        Color(249, 115, 22),  // Group 2: Orange
        Color(16, 185, 129),  // Group 3: Emerald
        Color(139, 92, 246),  // Group 4: Purple
        Color(234, 179, 8),   // Group 5: Amber
        Color(236, 72, 153),  // Group 6: Pink
        Color(99, 102, 241),  // Group 7: Indigo
        Color(100, 116, 139)  // Group 8: Slate
    )

    private val BgColor = Color(248, 250, 252)
    private val CardFill = Color(255, 255, 255)
    private val InkColor = Color(15, 23, 42)
    private val MutedColor = Color(100, 116, 139)
    private val BorderColor = Color(203, 213, 225)
    private val GridLineColor = Color(226, 232, 240)
    private val UnassignedColor = Color(148, 163, 184)
    private val Frc = new FontRenderContext(new AffineTransform(), true, true)

    private def groupColor(idx: Int): Color =
        GroupPalette(math.floorMod(idx, GroupPalette.size))

    private def withAlpha(c: Color, alpha: Int): Color =
        Color(c.getRed, c.getGreen, c.getBlue, alpha)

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
        cd.stroke(InkColor)
        cd.strokeWeight(1.6)
        cd.drawShape(path)
    }

    private def hStack(leftToRight: Seq[Picture], gap: Double = 10.0): Picture = {
        val spaced = leftToRight.flatMap(p => Seq(p, Picture.hgap(gap))).dropRight(1)
        picRowCentered(spaced)
    }

    def run(
        k: Int = 3,
        preset: String = "mystery-leaves",
        seed: Long = 42L
    ): Unit = {
        cleari()
        originBottomLeft()
        disablePanAndZoom()

        val engine = ClusterPlayground(k = k, preset = preset, seed = seed)
        val w = canvasBounds.width
        val h = canvasBounds.height
        val refW = 840.0
        val refH = 560.0
        val sc = math.min(1.25, math.min(w / refW, h / refH))
        val ox = (w - refW * sc) / 2.0
        val oy = (h - refH * sc) / 2.0

        val plotX = 34.0
        val plotY = 82.0
        val plotW = 496.0
        val plotH = 398.0

        val hudX = 550.0
        val hudY = 82.0
        val hudW = 256.0
        val hudH = 398.0

        @volatile var seedCounter = seed
        @volatile var autoRunning = false
        @volatile var lastAutoTick = epochTime
        @volatile var dirty = true

        def renderCanvas(cd: CanvasDraw): Unit = {
            val snap: ClusterSnapshot = engine.snapshot
            cd.background(BgColor)
            cd.pushMatrix()
            cd.translate(ox, oy)
            cd.scale(sc)

            // Header
            drawTextCentered(cd, "Cluster Playground — Unsupervised Learning", refW / 2.0, 524.0, 21, InkColor, bold = true)
            drawTextCentered(
                cd,
                s"Preset: ${snap.preset}   |   k = ${snap.k}   |   Seed: ${snap.seed}",
                refW / 2.0,
                499.0,
                13,
                MutedColor
            )

            // Plot card background & gridlines
            cd.fill(CardFill)
            cd.stroke(BorderColor)
            cd.strokeWeight(1.5)
            cd.rect(plotX, plotY, plotW, plotH)

            cd.noFill()
            cd.stroke(GridLineColor)
            cd.strokeWeight(1.0)
            for (step <- 1 to 3) {
                val gx = plotX + plotW * step / 4.0
                val gy = plotY + plotH * step / 4.0
                cd.line(gx, plotY, gx, plotY + plotH)
                cd.line(plotX, gy, plotX + plotW, gy)
            }

            // Dot-to-centroid connectors
            snap.points.indices.foreach { i =>
                val assigned = snap.assignments(i)
                if (assigned >= 0 && assigned < snap.centroids.size) {
                    val p = snap.points(i)
                    val ctr = snap.centroids(assigned)
                    cd.noFill()
                    cd.stroke(withAlpha(groupColor(assigned), 95))
                    cd.strokeWeight(1.3)
                    cd.line(
                        plotX + p.x * plotW, plotY + p.y * plotH,
                        plotX + ctr.x * plotW, plotY + ctr.y * plotH
                    )
                }
            }

            // Data points (CanvasDraw.ellipse takes diameters)
            snap.points.indices.foreach { i =>
                val p = snap.points(i)
                val assigned = snap.assignments(i)
                val fill = if (assigned >= 0) groupColor(assigned) else UnassignedColor
                cd.fill(fill)
                cd.stroke(CardFill)
                cd.strokeWeight(1.6)
                cd.ellipse(plotX + p.x * plotW, plotY + p.y * plotH, 13.0, 13.0)
            }

            // Star centroids with 1-indexed badges
            snap.centroids.zipWithIndex.foreach { case (ctr, idx) =>
                val cx = plotX + ctr.x * plotW
                val cy = plotY + ctr.y * plotH
                drawStar(cd, cx, cy, outerR = 14.0, innerR = 6.2, fill = groupColor(idx))
                drawTextCentered(cd, s"${idx + 1}", cx, cy - 4.0, 10, CardFill, bold = true)
            }

            if (snap.points.isEmpty) {
                drawTextCentered(
                    cd,
                    "Click anywhere inside this box to drop unlabelled dots!",
                    plotX + plotW / 2.0,
                    plotY + plotH / 2.0,
                    14,
                    MutedColor
                )
            }

            // Right HUD panel
            cd.fill(CardFill)
            cd.stroke(BorderColor)
            cd.strokeWeight(1.5)
            cd.rect(hudX, hudY, hudW, hudH)

            cd.fill(Color(241, 245, 249))
            cd.noStroke()
            cd.rect(hudX + 1.0, hudY + hudH - 42.0, hudW - 2.0, 41.0)
            drawTextCentered(cd, "Live K-Means HUD", hudX + hudW / 2.0, hudY + hudH - 27.0, 15, InkColor, bold = true)

            val statusColor =
                if (snap.converged) Color(5, 150, 105)
                else if (autoRunning) Color(37, 99, 235)
                else MutedColor
            val statusText =
                if (snap.converged) "Converged!"
                else if (autoRunning) "Running..."
                else snap.phase
            val spreadStr =
                if (snap.assignments.exists(_ >= 0)) f"${snap.averageSpread}%.3f"
                else "—"

            val lx = hudX + 18.0
            drawTextLeft(cd, s"Iteration: ${snap.iteration}", lx, hudY + hudH - 70.0, 15, InkColor, bold = true)
            drawTextLeft(cd, s"Status: $statusText", lx, hudY + hudH - 96.0, 14, statusColor, bold = true)
            drawTextLeft(cd, s"Total Dots: ${snap.points.size}", lx, hudY + hudH - 122.0, 13, MutedColor)
            drawTextLeft(cd, s"Avg Spread: $spreadStr", lx, hudY + hudH - 144.0, 13, MutedColor)

            cd.stroke(GridLineColor)
            cd.strokeWeight(1.0)
            cd.line(hudX + 14.0, hudY + hudH - 160.0, hudX + hudW - 14.0, hudY + hudH - 160.0)

            drawTextLeft(cd, "Discovered Groups:", lx, hudY + hudH - 182.0, 13, InkColor, bold = true)
            var gy = hudY + hudH - 208.0
            for (idx <- 0 until snap.k) {
                val count = if (idx < snap.groupCounts.size) snap.groupCounts(idx) else 0
                cd.fill(groupColor(idx))
                cd.stroke(InkColor)
                cd.strokeWeight(1.0)
                cd.ellipse(lx + 7.0, gy + 4.0, 11.0, 11.0)
                drawTextLeft(cd, s"Group ${idx + 1}: $count dots", lx + 20.0, gy, 13, InkColor)
                gy -= 22.0
            }

            drawTextCentered(cd, "Click inside plot to add dots", hudX + hudW / 2.0, hudY + 34.0, 11, MutedColor)
            drawTextCentered(cd, "Groups stay numbered (no labels)", hudX + hudW / 2.0, hudY + 16.0, 11, MutedColor)

            cd.popMatrix()
        }

        class ClusterSketch {
            def setup(cd: CanvasDraw): Unit = {
                renderCanvas(cd)
                dirty = false
            }

            def drawLoop(cd: CanvasDraw): Unit = {
                if (autoRunning) {
                    val now = epochTime
                    if (now - lastAutoTick >= 0.22) {
                        lastAutoTick = now
                        val changed = engine.step()
                        if (!changed || engine.isConverged) {
                            autoRunning = false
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

        val sketchPic = Picture.fromSketch(new ClusterSketch)
        sketchPic.onMouseClick { (mx, my) =>
            val lx = (mx - ox) / sc
            val ly = (my - oy) / sc
            if (lx >= plotX && lx <= plotX + plotW && ly >= plotY && ly <= plotY + plotH) {
                val nx = (lx - plotX) / plotW
                val ny = (ly - plotY) / plotH
                autoRunning = false
                engine.addPoint(nx, ny)
                dirty = true
            }
        }

        val rawControls = hStack(Seq(
            AppUi.button("Step", AppUi.ButtonStyles.primary, minWidth = 96) {
                autoRunning = false
                engine.step()
                dirty = true
            },
            AppUi.button("Run All", AppUi.ButtonStyles.success, minWidth = 104) {
                if (!engine.isConverged && engine.points.nonEmpty) {
                    autoRunning = true
                    lastAutoTick = epochTime - 0.25
                    dirty = true
                }
            },
            AppUi.button("New Random Start", AppUi.ButtonStyles.neutral, minWidth = 160) {
                autoRunning = false
                seedCounter += 1L
                engine.reseed(seedCounter)
                dirty = true
            },
            AppUi.button("Reset", AppUi.ButtonStyles.neutral, minWidth = 90) {
                autoRunning = false
                seedCounter = seed
                engine.reset()
                dirty = true
            },
            AppUi.button("Close", AppUi.ButtonStyles.danger, minWidth = 86) {
                stopAnimation()
            }
        ), gap = 10.0)
        val controls = if (sc < 1.0) rawControls.withScaling(sc) else rawControls

        val release = AppUi.own {
            autoRunning = false
            controls.erase()
            sketchPic.erase()
        }
        onAnimationStop { release() }

        sketchPic.draw()
        controls.invisible()
        controls.draw()
        val cb = controls.bounds
        controls.offset(
            ox + (refW * sc - cb.width) / 2.0 - cb.getMinX,
            oy + 18.0 * sc - cb.getMinY
        )
        controls.visible()
    }
}
