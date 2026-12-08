// #include /webcam.kojo

net.kogics.kojo.aiapp.OfflineModels.enable()

object BookletUi {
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
    // Scene updates are serialized on the EDT; each fresh picture is drawn once.
    class FrameDisplay {
        private var previous: Option[Picture] = None
        @volatile private var closed = false
        def show(next: Picture): Unit = net.kogics.kojo.util.Utils.runInSwingThread {
            if (!closed) {
                drawCentered(next)
                previous.foreach(_.erase())
                previous = Some(next)
            }
        }
        def close(): Unit = {
            closed = true
            net.kogics.kojo.util.Utils.runInSwingThread {
                previous.foreach(_.erase())
                previous = None
            }
        }
    }
    def webcam(process: java.awt.image.BufferedImage => Picture)(release: => Unit): Unit = {
        val feed = new WebCamFeed(0, 5)
        val display = new FrameDisplay
        val stopFeed = own { feed.stopCapture(); display.close() }
        onAnimationStop { stopFeed() }
        animate { () }
        runInBackground {
            try feed.startCapture { mat =>
                val img = try matToBufferedImage(mat) finally mat.close()
                val content = process(img)
                display.show(picColCentered(content, Picture.vgap(8), button("Stop") { stopAnimation() }))
            } finally { stopFeed(); release }
        }
    }
}
