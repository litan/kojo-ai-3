// #include /app-ui.kojo
import net.kogics.kojo.aiapp.{ImageClassifier => CompiledImageClassifier}

object ImageClassifier {
    def train(dataDir: String, epochs: Int = 3, seed: Long = 42,
              backboneDir: String = resolvedPath("models/resnet18_embedding")): CompiledImageClassifier =
        CompiledImageClassifier.train(dataDir, epochs, seed, backboneDir)
    def load(modelDir: String): CompiledImageClassifier = CompiledImageClassifier.load(resolvedPath(modelDir))
}

object ImageClassifierApp {
    def clearData(dataDir: String): Unit = {
        require(dataDir != null && dataDir.trim.nonEmpty, "Provide a non-empty data directory")
        val scriptDir = java.nio.file.Paths.get(resolvedPath(".")).toAbsolutePath.normalize()
        val root = java.nio.file.Paths.get(resolvedPath(dataDir)).toAbsolutePath.normalize()
        require(
            root != scriptDir && root.startsWith(scriptDir) && !java.nio.file.Files.isSymbolicLink(root),
            s"Refusing to clear directory outside script folder ($scriptDir): $root"
        )
        if (java.nio.file.Files.isDirectory(root)) {
            val paths = {
                val stream = java.nio.file.Files.walk(root)
                try {
                    import scala.jdk.CollectionConverters._
                    stream.iterator().asScala.filter(_ != root).toVector
                } finally stream.close()
            }
            paths.sortBy(-_.getNameCount).foreach(java.nio.file.Files.deleteIfExists)
        }
        java.nio.file.Files.createDirectories(root)
    }
    def captureWebcam(dataDir: String, label: String, count: Int = 20): Unit = {
        require(count > 0 && label.nonEmpty && label != "." && label != ".." && !label.contains("/") && !label.contains("\\"),
            "Provide a valid class name and positive photo count")
        val dir = java.nio.file.Paths.get(resolvedPath(dataDir), label)
        java.nio.file.Files.createDirectories(dir)
        val captureAt = new java.util.concurrent.atomic.AtomicReference[Option[Long]](None)
        val captureDone = new java.util.concurrent.CountDownLatch(1)
        var saved = 0
        val session = java.util.UUID.randomUUID().toString
        AppUi.webcamLoop(fps = 3, release = captureDone.countDown()) { (img, stop) =>
            val deadline = captureAt.get()
            val now = System.nanoTime()
            val capturing = deadline.exists(t => now - t >= 0L)
            if (capturing && saved < count) {
                javax.imageio.ImageIO.write(img, "jpg", dir.resolve(s"$session-$saved.jpg").toFile)
                saved += 1
            }
            val status =
                if (deadline.isDefined && !capturing) s"$label: get ready..."
                else if (deadline.isEmpty && saved > 0) s"$label: paused ($saved / $count)"
                else s"$label: $saved / $count"
            if (saved >= count) stop()
            picColCentered(AppUi.photo(img),
                Picture.vgap(12),
                Picture.text(status, 20, black),
                Picture.vgap(12),
                picRowCentered(
                    AppUi.button("Start", AppUi.ButtonStyles.success) {
                        captureAt.compareAndSet(None, Some(System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(1)))
                    },
                    Picture.hgap(10),
                    AppUi.button("Pause", AppUi.ButtonStyles.neutral) {
                        captureAt.set(None)
                    }))
        }
        try captureDone.await()
        catch {
            case e: InterruptedException =>
                AppUi.close()
                throw e
        }
        require(saved >= count, s"Webcam capture ended early for $label ($saved / $count)")
        val proceed = new java.util.concurrent.CountDownLatch(1)
        val donePic = picColCentered(
            Picture.text(s"Capture done for $label ($saved / $count)", 20, black),
            Picture.vgap(12),
            AppUi.button("Proceed", AppUi.ButtonStyles.primary) {
                proceed.countDown()
            }
        )
        drawCentered(donePic)
        val releaseDone = AppUi.own { donePic.erase() }
        try proceed.await()
        finally releaseDone()
    }
    def testFolderInteractive(model: CompiledImageClassifier, testDir: String): Unit = {
        val root = java.nio.file.Paths.get(resolvedPath(testDir))
        val stream = java.nio.file.Files.walk(root)
        val files = try {
            import scala.jdk.CollectionConverters._
            stream.iterator().asScala.filter(p => java.nio.file.Files.isRegularFile(p) &&
                p.toString.toLowerCase.matches(".*\\.(jpg|jpeg|png|bmp)")).toVector.sortBy(_.toString)
        } finally stream.close()
        AppUi.gallery(files, path => {
            val img = javax.imageio.ImageIO.read(path.toFile)
            require(img != null, s"Unreadable image: $path")
            picColCentered(AppUi.photo(img), Picture.vgap(12), AppUi.probabilities(model.predict(img)))
        }) { model.close() }
    }
    def testWebcam(model: CompiledImageClassifier): Unit = AppUi.webcam(img =>
        picColCentered(AppUi.photo(img), Picture.vgap(12), AppUi.probabilities(model.predict(img)))) { model.close() }
}
