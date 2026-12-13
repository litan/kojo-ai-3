// #include /app-ui.kojo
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
        val captureAt = new java.util.concurrent.atomic.AtomicReference[Option[Long]](None)
        val aborted = new java.util.concurrent.atomic.AtomicBoolean(false)
        val captureDone = new java.util.concurrent.CountDownLatch(1)
        var saved = 0
        val session = java.util.UUID.randomUUID().toString
        def abortScript(): Nothing = {
            kojoCtx.stopScript()
            Thread.sleep(500)
            throw new InterruptedException(s"Capture stopped for $label")
        }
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
                    AppUi.button("Stop", AppUi.ButtonStyles.danger) {
                        aborted.set(true)
                        kojoCtx.stopScript()
                        stop()
                    }))
        }
        try captureDone.await()
        catch {
            case e: InterruptedException =>
                AppUi.close()
                throw e
        }
        if (aborted.get() || saved < count) abortScript()
        val proceed = new java.util.concurrent.CountDownLatch(1)
        val proceeded = new java.util.concurrent.atomic.AtomicBoolean(false)
        val donePic = picColCentered(
            Picture.text(s"Capture done for $label ($saved / $count)", 20, black),
            Picture.vgap(12),
            AppUi.button("Proceed", AppUi.ButtonStyles.primary) {
                proceeded.set(true)
                proceed.countDown()
            }
        )
        drawCentered(donePic)
        val releaseDone = AppUi.own {
            donePic.erase()
            proceed.countDown()
        }
        try proceed.await()
        finally releaseDone()
        if (!proceeded.get()) abortScript()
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
        AppUi.gallery(files, path => {
            val img = javax.imageio.ImageIO.read(path.toFile)
            require(img != null, s"Unreadable image: $path")
            picColCentered(AppUi.photo(img), Picture.vgap(8), AppUi.probabilities(model.predict(img)))
        }) { model.close() }
    }
    def testWebcam(): Unit = AppUi.webcam(img =>
        picColCentered(AppUi.photo(img), Picture.vgap(8), AppUi.probabilities(model.predict(img)))) { model.close() }
}
