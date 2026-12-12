package net.kogics.kojo

import aiapp.FaceVerifier
import org.scalatest.funsuite.AnyFunSuite

class FaceVerifierSpec extends AnyFunSuite with CompanionFixtures {
  for ((name, other, expected) <- Seq(
    ("identical", Array(1f, 0f), 1.0),
    ("orthogonal", Array(0f, 1f), 0.5),
    ("opposite", Array(-1f, 0f), 0.0))) {
    test(s"cosine similarity maps $name embeddings to $expected") {
      near(FaceVerifier.cosineSimilarity(Array(1f, 0f), other), expected)
    }
  }

  for ((name, left, right) <- Seq(
    ("zero norm", Array(0f), Array(1f)),
    ("different dimensions", Array(1f), Array(1f, 0f)),
    ("empty embeddings", Array.empty[Float], Array.empty[Float]),
    ("NaN", Array(Float.NaN), Array(1f)),
    ("infinity", Array(1f), Array(Float.PositiveInfinity)))) {
    test(s"cosine similarity rejects $name") {
      intercept[IllegalArgumentException] { FaceVerifier.cosineSimilarity(left, right) }
    }
  }

  for (threshold <- Seq(-0.01f, 1.01f, Float.NaN)) {
    test(s"photo comparison rejects threshold $threshold before loading assets") {
      intercept[IllegalArgumentException] {
        FaceVerifier.comparePhotoPairs("/unused", threshold, "/unused", "/unused")
      }
    }
  }
}
