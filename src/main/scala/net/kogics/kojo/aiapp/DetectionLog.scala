package net.kogics.kojo.aiapp

import java.nio.file.{Files, Paths}
import ai.djl.modality.cv.output.DetectedObjects

final class DetectionLog(outCsv: String, watchClasses: Seq[String]) extends AutoCloseable {
  private val path = Paths.get(outCsv).toAbsolutePath
  Files.createDirectories(path.getParent)
  private val writer = Files.newBufferedWriter(path)
  private def quote(value: String): String = "\"" + value.replace("\"", "\"\"") + "\""
  private def row(values: Seq[String]): Unit = { writer.write(values.map(quote).mkString(",")); writer.newLine(); writer.flush() }
  row(Seq("Timestamp", "Source") ++ watchClasses)
  def append(source: String, counts: Map[String, Int]): Unit = synchronized {
    row(Seq(java.time.Instant.now().toString, source) ++ watchClasses.map(c => counts.getOrElse(c, 0).toString))
  }
  def close(): Unit = synchronized { writer.close() }
}
