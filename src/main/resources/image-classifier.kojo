// #include /companion-ui.kojo
import net.kogics.kojo.aiapp.{ImageClassifier => CompiledImageClassifier}

object ImageClassifier {
    def train(dataDir: String, epochs: Int = 3, seed: Long = 42,
              backboneDir: String = resolvedPath("models/resnet18_embedding")): CompiledImageClassifier =
        CompiledImageClassifier.train(dataDir, epochs, seed, backboneDir)
    def load(modelDir: String): CompiledImageClassifier = CompiledImageClassifier.load(resolvedPath(modelDir))
    def captureWebcam(dataDir: String, label: String, count: Int = 20): Unit = {
        require(count > 0 && label.nonEmpty && !label.contains("/") && !label.contains("\\"), "Provide a class name and positive photo count")
        val dir = java.nio.file.Paths.get(resolvedPath(dataDir), label)
        java.nio.file.Files.createDirectories(dir)
        var started = false
        var saved = 0
        val session = java.util.UUID.randomUUID().toString
        val feed = new WebCamFeed(0, 3)
        val display = new BookletUi.FrameDisplay
        val stopFeed = BookletUi.own { feed.stopCapture(); display.close() }
        onAnimationStop { stopFeed() }
        animate { () }
        runInBackground {
            try feed.startCapture { mat =>
                val img = try matToBufferedImage(mat) finally mat.close()
                if (started && saved < count) {
                    javax.imageio.ImageIO.write(img, "jpg", dir.resolve(s"$session-$saved.jpg").toFile)
                    saved += 1
                }
                display.show(picColCentered(BookletUi.photo(img), Picture.vgap(8),
                    Picture.text(s"$label: $saved / $count", 20, black),
                    picRowCentered(BookletUi.button("Start") { started = true }, Picture.hgap(8),
                        BookletUi.button("Stop") { stopAnimation() })))
                if (saved >= count) feed.stopCapture()
            } finally { stopFeed() }
        }
    }
}
implicit class ImageClassifierOps(model: CompiledImageClassifier) {
    def testFolderInteractive(testDir: String): Unit = {
        val root = java.nio.file.Paths.get(resolvedPath(testDir))
        val stream = java.nio.file.Files.walk(root)
        val files = try {
            import scala.jdk.CollectionConverters._
            stream.iterator().asScala.filter(p => java.nio.file.Files.isRegularFile(p) &&
                p.toString.toLowerCase.matches(".*\\.(jpg|jpeg|png|bmp)")).toVector.sortBy(_.toString)
        } finally stream.close()
        BookletUi.gallery(files, path => {
            val img = javax.imageio.ImageIO.read(path.toFile)
            require(img != null, s"Unreadable image: $path")
            picColCentered(BookletUi.photo(img), Picture.vgap(8), BookletUi.probabilities(model.predict(img)))
        }) { model.close() }
    }
    def testWebcam(): Unit = BookletUi.webcam(img =>
        picColCentered(BookletUi.photo(img), Picture.vgap(8), BookletUi.probabilities(model.predict(img)))) { model.close() }
}
