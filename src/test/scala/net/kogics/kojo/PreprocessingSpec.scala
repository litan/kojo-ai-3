package net.kogics.kojo

import org.scalatest.funsuite.AnyFunSuite

class PreprocessingSpec extends AnyFunSuite {
  test("standard scaling maps a constant feature to zeros") {
    val scaler = new preprocess.StandardScaler()
    assert(scaler.fitTransform(Array(3.0, 3.0)).sameElements(Array(0.0, 0.0)))
  }
}
