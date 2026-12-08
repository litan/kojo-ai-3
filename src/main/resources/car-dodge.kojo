object CarDodgeGame {
  def play(mode: String, modelFile: String = ""): Unit = {

cleari()
originBottomLeft()
drawStage(black)

require(mode == "rule" || mode == "nn", "Mode must be rule or nn")
val model2 = if (mode == "nn") {
    val model = new NeuralNet()
    try { model.load(modelFile); Some(model) } catch { case e: Throwable => model.close(); throw e }
} else None
BookletUi.own { model2.foreach(_.close()) }
onAnimationStop { BookletUi.close() }


val myCar = Picture.rectangle(40, 80)
myCar.setPenColor(cm.darkGray)
myCar.setFillColor(cm.lightBlue)
myCar.setPosition(cwidth / 2, cheight / 2)
draw(myCar)

def otherCarMaker(x: Double) = {
    val car = Picture.rectangle(40, 80)
    car.setPenColor(cm.darkGray)
    car.setFillColor(cm.lightCoral)
    car.setPosition(x, cheight)
    car
}

val cars = HashSet.empty[Picture]

val otherSpeed = 250
val mySpeed = 250

timer(1000) {
    val otherCar = otherCarMaker(myCar.position.x)
    draw(otherCar)
    cars.add(otherCar)
}


def otherCarXVel(car: Picture, otherCar: Picture): Double = {
    val relativeLoc = -(otherCar.position - car.position).x.signum
    val d = car.distanceTo(otherCar)
    val safeD = math.max(d, 1.0)
    val yy = model2.map(_.predict(Array(safeD))(0)).getOrElse((otherSpeed / safeD) * 10.0)
//    println(d, yy)
    val ret = yy * relativeLoc * 0.5
    ret
}

var prevTick = epochTime

animate {
    val currTick = epochTime
    val dt = currTick - prevTick
    prevTick = currTick

    repeatFor(cars.toSeq) { car =>
        car.translate(otherCarXVel(myCar, car) * dt, -otherSpeed * dt)
        if (car.collidesWith(myCar)) {
            stopAnimation()
            drawCenteredMessage("You Lose", red, 30)
        }

        if (car.collidesWith(stageBot)) {
            car.erase()
            cars.remove(car)
        }
    }

    if (isKeyPressed(Kc.VK_UP)) {
        myCar.translate(0, mySpeed * dt)
    }
    if (isKeyPressed(Kc.VK_DOWN)) {
        myCar.translate(0, -mySpeed * dt)
    }
    if (isKeyPressed(Kc.VK_RIGHT)) {
        myCar.translate(mySpeed * dt, 0)
    }
    if (isKeyPressed(Kc.VK_LEFT)) {
        myCar.translate(-mySpeed * dt, 0)
    }
}
showGameTime(15, "You Win", green, 15)
activateCanvas()
showFps(white, 15)
  }
}
