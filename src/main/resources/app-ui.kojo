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
    def button(label: String)(action: => Unit): Picture = {
        val pic = picStackCentered(
            Picture.rectangle(120, 38).withFillColor(cm.lightBlue).withPenColor(gray),
            Picture.text(label, 16, black)
        )
        pic.onMouseClick { (_, _) => action }
        pic
    }
    def probabilities(values: Seq[(String, Double)]): Picture = {
        picColCentered(values.map { case (name, probability) =>
            picRowCentered(Picture.text(f"$name: ${probability * 100}%.1f%%", 16, black), Picture.hgap(8),
                picStack(Picture.rectangle(120, 14).withPenColor(gray),
                    Picture.rectangle(math.max(0, probability * 120), 14).withFillColor(cm.darkOrange).withNoPen()))
        })
    }
    def gallery(files: Vector[java.nio.file.Path], render: java.nio.file.Path => Picture)(release: => Unit): Unit = {
        val releaseGallery = own(release)
        var index = 0
        def show(): Unit = {
            erasePictures()
            val content = render(files(index))
            val controls = picRowCentered(
                button("Previous") { index = (index + files.size - 1) % files.size; show() },
                Picture.hgap(10),
                button("Next") { index = (index + 1) % files.size; show() },
                Picture.hgap(10), button("Close") { stopAnimation() }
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
            picColCentered(process(img), Picture.vgap(8), button("Stop") { stop() })
        }
}
