// #include /companion-ui.kojo
import net.kogics.kojo.aiapp.{ObjectDetector, DetectionLog}
import ai.djl.modality.cv.output.DetectedObjects

implicit class ObjectDetectorOps(detector: ObjectDetector) {
    private def files(photoDir: String): Vector[java.nio.file.Path] = {
        import scala.jdk.CollectionConverters._
        val stream = java.nio.file.Files.list(java.nio.file.Paths.get(resolvedPath(photoDir)))
        try stream.iterator().asScala.filter(p => java.nio.file.Files.isRegularFile(p) &&
            p.toString.toLowerCase.matches(".*\\.(jpg|jpeg|png|bmp)")).toVector.sortBy(_.toString)
        finally stream.close()
    }
    private def alert(img: java.awt.image.BufferedImage, alertOn: String): Picture = {
        val (objects, marked) = detector.findObjects(img)
        val present = detector.countClasses(objects, Seq(alertOn))(alertOn) > 0
        picColCentered(BookletUi.photo(marked), Picture.vgap(8),
            Picture.text(if (present) s"ALERT: $alertOn detected" else s"No $alertOn detected", 24, if (present) red else green))
    }
    def runPhotoAlert(photoDir: String, alertOn: String): Unit = {
        try BookletUi.gallery(files(photoDir), path => alert(javax.imageio.ImageIO.read(path.toFile), alertOn)) { detector.close() }
        catch { case e: Throwable => detector.close(); throw e }
    }
    def runWebcamAlert(alertOn: String): Unit = BookletUi.webcam(img => alert(img, alertOn)) { detector.close() }
    def runCounterAndLog(photoDir: String, watchClasses: Seq[String], outCsv: String, useWebcam: Boolean): Unit = {
        val log = new DetectionLog(resolvedPath(outCsv), watchClasses)
        def render(img: java.awt.image.BufferedImage, source: String): Picture = {
            val (objects, marked) = detector.findObjects(img)
            val counts = detector.countClasses(objects, watchClasses)
            log.append(source, counts)
            picColCentered(BookletUi.photo(marked), Picture.vgap(8),
                Picture.text(watchClasses.map(c => s"$c: ${counts(c)}").mkString("   "), 20, black))
        }
        if (useWebcam) BookletUi.webcam(img => render(img, "webcam")) { log.close(); detector.close() }
        else {
            val photos = try files(photoDir) catch { case e: Throwable => log.close(); detector.close(); throw e }
            val rendered = try photos.map { path =>
                path -> render(javax.imageio.ImageIO.read(path.toFile), path.getFileName.toString)
            }.toMap finally { log.close(); detector.close() }
            println(s"Saved detection counts to ${resolvedPath(outCsv)}")
            BookletUi.gallery(photos, path => rendered(path).copy) { () }
        }
    }
}
