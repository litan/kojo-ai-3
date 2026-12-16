#!/usr/bin/env python3
"""Expand resource includes and generate Scala wrappers for Kojo API compile checks.
Usage: python3 scripts/check-booklet-scripts.py; compile target/booklet-scripts/*.scala
against compiled kojo-ai classes, Kojo's JARs, and runtime dependencies.
"""
from pathlib import Path
import re
root = Path(__file__).resolve().parents[1]
out = root / 'target/booklet-scripts'
out.mkdir(parents=True, exist_ok=True)
for stale in out.glob('lab-*.scala'):
    stale.unlink()
labs = sorted((root / 'examples/ai-companion').glob('lab-*.kojo'))
assert len(labs) == 14, f'Expected 14 lab scripts, found {len(labs)}'
for lab in labs:
    seen = set()
    def expand(path):
        if path in seen:
            return ''
        seen.add(path)
        text = path.read_text()
        def include(match):
            return expand(root / 'src/main/resources' / match[1].lstrip('/'))
        return re.sub(r'^// #include (\S+)\s*$', include, text, flags=re.M)
    source = expand(lab)
    prelude = '''class LabCHECK(val builtins: net.kogics.kojo.lite.Builtins) {
import builtins._
import builtins.TSCanvas._
import builtins.Tw._
'''.replace('CHECK', lab.stem.replace('-', '_'))
    (out / (lab.stem + '.scala')).write_text(prelude + source + '\n}\n')
print(f'Generated {len(labs)} compile-check wrappers in {out}')
# A headless runtime wrapper exercises promoted model training and persistence.
# Drawing methods are type-checked against Kojo but never invoked here.
netlib = '''object NetlibNativeChecks {
val builtins: net.kogics.kojo.lite.Builtins = null
import scala.collection.mutable.ArrayBuffer
import builtins.{resolvedPath => _, ArrayBuffer => _, println => _, _}
import builtins.TSCanvas._
import builtins.Tw._
def resolvedPath(path: String): String = java.nio.file.Paths.get(path).toAbsolutePath.toString
'''
for name in ('nn.kojo', 'neural-net.kojo', 'classification-net.kojo'):
    netlib += re.sub(r'^// #include .*$', '', (root / 'src/main/resources' / name).read_text(), flags=re.M) + '\n'
netlib += '''
def checkEpochLoss(): Unit = {
    val classifier = new ClassificationNet(1, 2)
    try {
        // Fixed logits [0, x] give distinct losses in batches of two and one.
        // A zero learning rate keeps the expected loss identical across epochs.
        classifier.params.head.set(Array(0f, 1f))
        classifier.params.last.set(Array(0f, 0f))
        val data = new ai.djl.training.dataset.ArrayDataset.Builder()
            .setData(classifier.nm.create(Array(0f, 1f, 2f)).reshape(3L, 1L))
            .optLabels(classifier.nm.create(Array(0L, 0L, 0L)))
            .setSampling(2, false).build()
        val losses = scala.collection.mutable.ArrayBuffer.empty[(Int, Double)]
        classifier.setTrainingListener((epoch: Int, loss: Double) => {
            losses.append((epoch, loss))
            ()
        })
        val output = new java.io.ByteArrayOutputStream()
        Console.withOut(output) { classifier.train(data, data, 2, _ => 0f) }
        val expected = Seq(0.0, 1.0, 2.0).map(x => math.log1p(math.exp(x))).sum / 3
        assert(losses.map(_._1).toSeq == Seq(1, 2))
        losses.foreach { case (_, loss) =>
            assert(math.abs(loss - expected) < 1e-6,
                s"Epoch loss must average all examples, including the short final batch: expected $expected, got $loss")
        }
        val printedLosses = output.toString("UTF-8").linesIterator
            .filter(_.startsWith("[Epoch ")).map(_.split("Loss – ").last.toDouble).toSeq
        assert(printedLosses == losses.map(_._2).toSeq, "Printed and listener losses must agree")
    } finally classifier.close()
}

def main(args: Array[String]): Unit = {
    checkEpochLoss()
    val dir = java.nio.file.Files.createTempDirectory("kojo-netlib-")
    val x = Array(1.0, 2.0, 3.0, 4.0)
    val model = new NeuralNet(64, 64)
    val expected = try {
        model.train(x, x.map(_ * 2), 10)
        val predicted = model.predict(x)
        model.save(dir.resolve("driver.params").toString)
        predicted
    } finally model.close()
    val savedFile = dir.resolve("driver.params")
    assert(java.nio.file.Files.size(savedFile) > 8192, "Exercise decoding across stream buffers")
    val truncated = dir.resolve("truncated.params")
    val bytes = java.nio.file.Files.readAllBytes(savedFile)
    java.nio.file.Files.write(truncated, bytes.dropRight(7))
    val broken = new NeuralNet()
    try {
        var rejected = false
        try broken.load(truncated.toString) catch { case scala.util.control.NonFatal(_) => rejected = true }
        assert(rejected, "Truncated tensor must not be accepted as EOF")
    } finally broken.close()
    val loaded = new NeuralNet()
    try {
        loaded.load(dir.resolve("driver.params").toString)
        assert(expected.zip(loaded.predict(x)).forall { case (a, b) => math.abs(a - b) < 1e-6 })
    } finally loaded.close()
    val (training, test) = net.kogics.kojo.nn.MnistOffline.load(args(0), 64)
    try for (hidden <- Seq(Seq(38, 12), Seq(16, 8))) {
        val dims = Seq(784) ++ hidden ++ Seq(10)
        val classifier = new ClassificationNet(dims: _*)
        try {
            var called = false
            classifier.setTrainingListener((ep: Int, loss: Double) => called = true)
            val initialWeights = classifier.params.head.toFloatArray
            classifier.train(training, test, 2, _ => {
                assert(!JniUtils.isGradMode(), "Collector must close before weight updates")
                0.01f
            })
            assert(called)
            assert(!initialWeights.sameElements(classifier.params.head.toFloatArray), "Training must update weights")
            assert(!JniUtils.isGradMode())
            val accuracy = classifier.testAccuracy(test)
            assert(accuracy >= 0 && accuracy <= 1)
            val file = dir.resolve("digits.model")
            classifier.save(file.toString)
            val manager = NDManager.newBaseManager()
            try {
                val parameters = scala.util.Using.resource(new java.io.DataInputStream(java.nio.file.Files.newInputStream(file))) { in =>
                    assert(in.readChar() == 'P')
                    Array.fill(6)(manager.decode(in))
                }
                val input = training.get(manager, 0).getData.head.reshape(1L, 784L)
                var actual = input
                for (i <- 0 until 6 by 2) {
                    actual = actual.matMul(parameters(i)).add(parameters(i + 1))
                    if (i < 4) actual = Activation.relu(actual)
                }
                val expected = classifier.modelFunction(input).softmax(1).toFloatArray
                assert(expected.zip(actual.softmax(1).toFloatArray).forall { case (a, b) => math.abs(a - b) < 1e-6 })
            } finally manager.close()
        } finally classifier.close()
    } finally { training.close(); test.close() }
    try managed { use =>
        use(gradientCollector)
        throw new IllegalArgumentException("test collector cleanup")
    } catch { case _: IllegalArgumentException => () }
    assert(!JniUtils.isGradMode())
    managed { use => use(gradientCollector) }
    assert(!JniUtils.isGradMode())
    println("Netlib native checks passed for both two-hidden-layer architectures")
}
}
'''
(out / 'NetlibNativeChecks.scala').write_text(netlib)
