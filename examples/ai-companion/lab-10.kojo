// Lab 10 (Grade 8): Train, Tune & Deploy a Neural Network (MNIST End-to-End)
// #include /netlib.kojo
// #include /plot.kojo

cleari()
clearOutput()

val seed = 40
initRandomGenerator(seed)
Engine.getInstance.setRandomSeed(seed)

// --- TWEAK ARCHITECTURE & EPOCHS ---
val hiddenLayers = Seq(38, 12) // Trial 1: Seq(16, 8) | Trial 2: Seq(38, 12)
val numEpochs    = 10          // Trial 1: 5       | Trial 2: 10 or 15
val subsetSize   = 12000       // CPU subset; measure runtime on your machine; use 60000 for full set

val (trainSet, testSet) = MnistOffline.load(
    dataDir = resolvedPath("models/mnist_data"),
    maxTrain = subsetSize
)

val lossChart = new LiveChart("MNIST Training Loss", "Epoch", "Loss", 1, numEpochs, 0, 1.5)

ndScoped { use =>
    val layers = Seq(784) ++ hiddenLayers ++ Seq(10)
    require(hiddenLayers.size == 2 && hiddenLayers.forall(_ > 0), "Use exactly two positive hidden-layer widths")
    use(trainSet)
    use(testSet)
    val model = use(new ClassificationNet(layers: _*))
    model.setTrainingListener((ep, loss) => lossChart.update(ep, loss))

    model.train(trainSet, testSet, numEpochs, ep => if (ep <= 8) 0.1f else 0.03f)
    println(f"Final Test Accuracy: ${model.testAccuracy(testSet) * 100}%.1f%%")
    model.save(resolvedPath("models/my_mnist.djl.model"))
}

// Next: test YOUR trained model live -> DigitReaderApp.run("models/my_mnist.djl.model")
