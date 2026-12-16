// Lab 04 (Grade 6): Pixels, Probabilities & Breaking a Digit Reader
// #include /netlib.kojo

cleari()
clearOutput()

val modelFile = resolvedPath("models/mnist.djl.model")

// Set showPixelGrid = true to inspect the 28x28 brightness values (0..255)
val showPixelGrid = true

// Draw digits inside the box! Try centered vs. far-edge "1", tilted "7", messy "4"
DigitReaderApp.run(
    modelFile = modelFile,
    showPixelGrid = showPixelGrid
)
