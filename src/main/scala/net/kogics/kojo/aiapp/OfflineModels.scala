package net.kogics.kojo.aiapp

/** Booklet applications fail locally when assets/native libraries are missing. */
object OfflineModels {
  def enable(): Unit = System.setProperty("ai.djl.offline", "true")
}
