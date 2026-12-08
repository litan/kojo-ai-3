object DigitReaderApp {
  def run(modelFile: String, showPixelGrid: Boolean = true): Unit = {
    val modelPath = modelFile
cleari()
clearOutput()
disablePanAndZoom()
val cb = canvasBounds

import java.io.File
import java.awt.image.BufferedImage
import net.kogics.kojo.util.Utils

// neural network stuff

class MnistModel(modelFile: String) {
    val nd = NDManager.newBaseManager()

    val params = load(6)
    val w1 = params(0); val b1 = params(1)
    val w2 = params(2); val b2 = params(3)
    val w3 = params(4); val b3 = params(5)
    require(w1.getShape.get(0) == 784 && w3.getShape.get(1) == 10 &&
        w1.getShape.get(1) == w2.getShape.get(0) && w2.getShape.get(1) == w3.getShape.get(0),
        "DigitReader requires 784 inputs, two hidden layers, and 10 outputs")

    def load(n: Int): Array[NDArray] = {
        import java.io._
        println(s"Loading model from file - $modelFile")
        managed { use =>
            val dis = use(new DataInputStream(
                new BufferedInputStream(new FileInputStream(modelFile))
            ))
            val header = dis.readChar()
            assert(header == 'P', "Not a valid model file - unknown param header")
            val params = ArrayBuffer.empty[NDArray]
            for (i <- 1 to n) {
                val p = nd.decode(dis)
                params.append(p)
            }
            params.toArray
        }
    }

    def modelFunction(x: NDArray): NDArray = {
        val l1 = x.matMul(w1).add(b1)
        val l1a = Activation.relu(l1)

        val l2 = l1a.matMul(w2).add(b2)
        val l2a = Activation.relu(l2)

        l2a.matMul(w3).add(b3).softmax(1)
    }

    def predict(x: NDArray): Long = {
        modelFunction(x).argMax(1).getLong()
    }

    def predictProbs(x: NDArray): Array[Float] = {
        modelFunction(x).toFloatArray
    }

    def close() {
        println("Closing ndarrays...")
        params.foreach(_.close())
        nd.close()
        println("Done")
    }
}

def imgBlueToNDArray(image: BufferedImage, nd: NDManager): NDArray = {
    import java.nio.FloatBuffer
    val h = image.getHeight
    val w = image.getWidth
    val imgBuffer = FloatBuffer.allocate(h * w * 1 * 4)

    for (y <- 0 until h) {
        for (x <- 0 until w) {
            val pixel = image.getRGB(x, y)
            val blue = pixel & 0xFF
            imgBuffer.put(blue.toFloat / 255f)
        }
    }
    imgBuffer.flip()
    val shape = Shape(1, image.getHeight * image.getWidth)
    val t2 = nd.create(imgBuffer, shape)
    t2
}

def imgBlueToGray(image: BufferedImage): BufferedImage = {
    val h = image.getHeight
    val w = image.getWidth
    val newImage = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)

    for (y <- 0 until h) {
        for (x <- 0 until w) {
            val pixel = image.getRGB(x, y)
            val blue = pixel & 0xFF
            newImage.setRGB(x, y, blue << 16 | blue << 8 | blue)
        }
    }
    newImage
}

val scriptDir = Utils.kojoCtx.baseDir
val resolvedModelFile = resolvedPath(modelPath)

require(
    new File(resolvedModelFile).exists,
    s"Cannot find MNIST model file: ${resolvedModelFile}")

val mnistNet = new MnistModel(resolvedModelFile)
BookletUi.own { mnistNet.close() }
onAnimationStop { BookletUi.close() }
val closeBtn = Button("Close reader") { stopAnimation(); erasePictures() }
var latestResult: Option[Picture] = None
var pixelResult: Option[Picture] = None
var resetRequested = false
var strokePicture: Option[Picture] = None
var displayedPath: List[(Double, Double)] = Nil

def clearResults(): Unit = {
    latestResult.foreach(_.erase())
    pixelResult.foreach(_.erase())
    latestResult = None
    pixelResult = None
}

def predict(inputTensor: NDArray): Int = {
    mnistNet.predict(inputTensor).toInt
}

def predictProbs(inputTensor: NDArray): Seq[(Int, String)] = {
    val probs = mnistNet.predictProbs(inputTensor)
    for ((prob, idx) <- probs.zipWithIndex) yield {
        (idx, f"${prob}%.2f")
    }
}

// drawing stuff

def resultPic(digitImg: BufferedImage, probs: Array[Float]): Picture = {
    val netInput = picRowCentered(
        Picture.text("Net Input: ").withPenColor(cm.darkBlue),
        Picture.hgap(5),
        Picture.image(digitImg)
    )
    val pics = ArrayBuffer[Picture](netInput, Picture.vgap(10))
    probs.zipWithIndex.foreach { case (p, idx) =>
        val pic = picRowCentered(
            Picture.text(idx).withPenColor(black),
            Picture.hgap(10),
            picStack(
                Picture.rectangle(100, 20).withNoPen(),
                Picture.rectangle(100 * p, 20).withFillColor(darkGray).withNoPen()
            ),
            Picture.hgap(10),
            Picture.text(f"${p}%.2f").withPenColor(black),
        )
        pics.append(pic)
        pics.append(Picture.vgap(5))
    }
    pics.append(Picture.vgap(10))
    pics.append(Picture.text("Prediction Probabilities", 20).withPenColor(cm.darkBlue))
    picColCentered(pics)
}

def pictureFromPath(path: List[(Double, Double)]): Picture = {
    Picture.fromVertexShape { shape =>
        shape.beginShape()
        for ((x, y) <- path) {
            shape.vertex(x, y)
        }
        shape.endShape()
    }
}

case class State(
    paths:     List[(Double, Double)] = List(),
    isDrawing: Boolean                = false
)

def initialState: State = State()

def go() {
    // Pictures are drawn once. Keep controls/results on the canvas and only
    // replace the stroke when it changes; wiping would lose their scene nodes.
    Picture.rect(100, 100).thatsTranslated(-50, -50).draw()
    draw(Picture.widget(clearBtn).withPosition(-36, -150))
    draw(Picture.widget(closeBtn).withPosition(-50, -200))

    animateWithState(initialState) { previousState =>
        val state = if (resetRequested) {
            resetRequested = false
            clearResults()
            strokePicture.foreach(_.erase())
            strokePicture = None
            initialState
        } else previousState

        if (strokePicture.isEmpty || displayedPath != state.paths) {
            strokePicture.foreach(_.erase())
            val stroke = picStack(
                Picture.rect(100, 100).thatsTranslated(-50, -50).withPenColor(white).withNoPen,
                if (state.paths.nonEmpty)
                    pictureFromPath(state.paths).withPenColor(blue).withPenThickness(14)
                else
                    Picture {}
            )
            stroke.draw()
            strokePicture = Some(stroke)
            displayedPath = state.paths
        }

        if (state.isDrawing && !isMousePressed) {
            ndScoped { _ =>
                val digitLargeImg = strokePicture.get.toImage
                val digitImg = new java.awt.image.BufferedImage(28, 28, java.awt.image.BufferedImage.TYPE_INT_RGB)
                val g = digitImg.createGraphics
                g.translate(0, 28)
                g.scale(1, -1)
                g.drawImage(digitLargeImg, 3, 3, 22, 22, null)
                g.dispose()

                val digitNDArray = imgBlueToNDArray(digitImg, mnistNet.nd)
                val predictionProbs = mnistNet.predictProbs(digitNDArray)

                val digitImgActual = imgBlueToGray(digitImg)
                clearResults()
                val result = resultPic(digitImgActual, predictionProbs).withTranslation(200, -150)
                draw(result)
                latestResult = Some(result)
                if (showPixelGrid) {
                    val cells = for (y <- 0 until 28; x <- 0 until 28) yield {
                        val value = digitImgActual.getRGB(x, y) & 255
                        picStackCentered(
                            Picture.rectangle(18, 18).withFillColor(new java.awt.Color(value, value, value)).withPenColor(gray),
                            Picture.text(value.toString, 6, if (value < 128) white else black)
                        ).withTranslation(-580 + x * 18, 260 - y * 18)
                    }
                    val grid = picStack(cells)
                    draw(grid)
                    pixelResult = Some(grid)
                }
            }
        }

        (state.isDrawing, isMousePressed) match {
            case (false, false) => state
            case (false, true) if mouseX >= -50 && mouseX <= 50 && mouseY >= -50 && mouseY <= 50 => {
                val mouseData = (mouseX, mouseY)
                State(
                    paths = List(mouseData),
                    isDrawing = true
                )
            }
            case (false, true) => state
            case (true, false) => state.copy(isDrawing = false)
            case (true, true) => {
                val mouseData = (mouseX, mouseY)
                state.copy(
                    paths = state.paths.appended(mouseData),
                    isDrawing = true
                )
            }
        }
    }
}

lazy val clearBtn = Button("Next") {
    resetRequested = true
}

go()

  }
}
