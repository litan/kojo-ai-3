// #include /webcam.kojo

net.kogics.kojo.aiapp.OfflineModels.enable()

object AppUi {
    private var cleanup: () => Unit = () => ()
    def close(): Unit = synchronized { val action = cleanup; cleanup = () => (); action() }
    def own(action: => Unit): () => Unit = synchronized {
        close()
        var released = false
        val release = () => synchronized { if (!released) { released = true; action } }
        cleanup = release
        release
    }
    case class ButtonStyle(fill: Color, hoverFill: Color, border: Color, text: Color)
    object ButtonStyles {
        val primary = ButtonStyle(Color(59, 130, 246), Color(37, 99, 235), Color(29, 78, 216), white)
        val success = ButtonStyle(Color(16, 185, 129), Color(5, 150, 105), Color(4, 120, 87), white)
        val danger  = ButtonStyle(Color(239, 68, 68), Color(220, 38, 38), Color(185, 28, 28), white)
        val neutral = ButtonStyle(Color(241, 245, 249), Color(226, 232, 240), Color(148, 163, 184), Color(30, 41, 59))
    }
    private def roundedRect(w: Double, h: Double, r: Double): Picture = Picture {
        setHeading(0)
        penUp()
        forward(r)
        penDown()
        repeat(2) {
            forward(w - 2 * r)
            left(90, r)
            forward(h - 2 * r)
            left(90, r)
        }
    }
    def button(
        label: String,
        style: ButtonStyle = ButtonStyles.primary,
        minWidth: Double = 120,
        height: Double = 40,
        radius: Double = 10
    )(action: => Unit): Picture = {
        val textPic = Picture.text(label, 16, style.text)
        val w = math.max(minWidth, textPic.bounds.width + 36)
        val face = roundedRect(w, height, radius)
            .withFillColor(style.fill)
            .withPenColor(style.border)
            .withPenThickness(1.5)
        val fg = picStackCentered(face, textPic)
        val shadow = roundedRect(w, height, radius)
            .withFillColor(Color(0, 0, 0, 38))
            .withNoPen()
            .withTranslation(1, -5)
        val pic = picStack(shadow, fg)
        pic.onMouseEnter { (_, _) => face.setFillColor(style.hoverFill) }
        pic.onMouseExit { (_, _) => face.setFillColor(style.fill) }
        pic.onMouseClick { (_, _) => action }
        pic
    }
    def probabilities(values: Seq[(String, Double)]): Picture = {
        if (values.isEmpty) Picture.vgap(0)
        else {
            val barW = 200.0
            val barH = 16.0
            val barR = barH / 2.0
            val topName = values.minBy { case (name, p) => (-p, name) }._1
            val items = values.sortBy(_._1).map { case (name, p) =>
                val clamped = math.max(0.0, math.min(1.0, p))
                val isTop = name == topName
                val textColor = if (isTop) Color(15, 23, 42) else Color(100, 116, 139)
                val fillColor = if (isTop) Color(16, 185, 129) else Color(148, 163, 184)
                val labelPic = Picture.text(name, 16, textColor)
                val pctPic = Picture.text(f"${clamped * 100}%.1f%%", 15, textColor)
                (labelPic, pctPic, clamped, fillColor)
            }
            val labelW = math.max(70.0, items.map(_._1.bounds.width).max + 6.0)
            val pctW = math.max(60.0, items.map(_._2.bounds.width).max + 4.0)
            val rows = items.map { case (labelPic, pctPic, clamped, fillColor) =>
                val labelSlot = picRowCentered(
                    Picture.hgap(math.max(0.0, labelW - labelPic.bounds.width)),
                    labelPic
                )
                val track = roundedRect(barW, barH, barR)
                    .withFillColor(Color(226, 232, 240))
                    .withPenColor(Color(203, 213, 225))
                    .withPenThickness(1.0)
                val fillW = clamped * barW
                val bar =
                    if (fillW < 4.0) track
                    else {
                        val fillR = math.min(barR, fillW / 2.0)
                        val fill = roundedRect(fillW, barH, fillR)
                            .withFillColor(fillColor)
                            .withNoPen()
                        picStack(track, fill)
                    }
                val pctSlot = picRowCentered(
                    Picture.hgap(math.max(0.0, pctW - pctPic.bounds.width)),
                    pctPic
                )
                picRowCentered(labelSlot, Picture.hgap(10), bar, Picture.hgap(10), pctSlot)
            }
            // picColCentered stacks bottom-to-top, so reverse to keep alphabetical order top-to-bottom.
            val spaced = rows.reverse.flatMap(r => Seq(r, Picture.vgap(8))).dropRight(1)
            picColCentered(spaced)
        }
    }
    def gallery(files: Vector[java.nio.file.Path], render: java.nio.file.Path => Picture)(release: => Unit): Unit = {
        val releaseGallery = own(release)
        var index = 0
        def show(): Unit = {
            erasePictures()
            val content = render(files(index))
            val controls = picRowCentered(
                button("Previous", ButtonStyles.neutral) { index = (index + files.size - 1) % files.size; show() },
                Picture.hgap(10),
                button("Next", ButtonStyles.neutral) { index = (index + 1) % files.size; show() },
                Picture.hgap(10), button("Close", ButtonStyles.danger) { stopAnimation() }
            )
            drawCentered(picColCentered(content, Picture.vgap(10),
                Picture.text(s"${index + 1}/${files.size}: ${files(index).getFileName}", 16, black),
                Picture.vgap(10), controls))
        }
        onAnimationStop { releaseGallery() }
        try {
            require(files.nonEmpty, "Photo folder contains no supported images")
            show(); animate { () }
        } catch { case e: Throwable => releaseGallery(); throw e }
    }
    def photo(image: java.awt.image.BufferedImage): Picture = {
        val scale = math.min(1.0, math.min(540.0 / image.getWidth, 330.0 / image.getHeight))
        Picture.image(image).withScaling(scale)
    }
    def webcamLoop(fps: Int = 5, release: => Unit = ())(
        onFrame: (java.awt.image.BufferedImage, () => Unit) => Picture
    ): Unit = {
        val feed = new WebCamFeed(0, fps)
        val stopped = new java.util.concurrent.atomic.AtomicBoolean(false)
        val stopFeed = own { stopped.set(true); feed.stopCapture() }
        runInBackground {
            var previous: Option[Picture] = None
            try feed.startCapture { mat =>
                val img = try matToBufferedImage(mat) finally mat.close()
                val next = onFrame(img, stopFeed)
                if (!stopped.get()) {
                    drawCentered(next)
                    previous.foreach(_.erase())
                    previous = Some(next)
                }
            } finally {
                previous.foreach(_.erase())
                stopFeed()
                release
            }
        }
    }
    def webcam(process: java.awt.image.BufferedImage => Picture, fps: Int = 5)(release: => Unit): Unit =
        webcamLoop(fps, release) { (img, stop) =>
            picColCentered(process(img), Picture.vgap(12), button("Stop", ButtonStyles.danger) { stop() })
        }
}
