// Lab 14 (Grade 8): Rules vs. Learned AI Inside a Live Game (Core Book Bridge)
// #include /netlib.kojo

cleari()
clearOutput()

// 1. The hand-coded steering rule from Grade 8 gaming-1 (car-speed.kojo):
val otherSpeed = 250.0
def ruleSpeed(distance: Double): Double = (otherSpeed / distance) * 10.0

// 2. Sample training data inside distances 60..350 px and train a NeuralNet to imitate it
val trainDists  = arrayOfDoubles(60, 351, step = 5.0)
val trainSpeeds = trainDists.map(ruleSpeed)

val nn = new NeuralNet(8, 8)
nn.train(trainDists, trainSpeeds, epochs = 400, lr = 0.05f)
nn.save(resolvedPath("models/car_driver.params"))

// 3. Compare Formula vs. NeuralNet INSIDE (150px) and OUTSIDE (480px) training range!
for (d <- Seq(80.0, 150.0, 280.0, 480.0)) {
    val exact = ruleSpeed(d)
    val learned = nn.predict(Array(d))(0)
    println(f"d = $d%5.0f px  |  Exact Rule: $exact%5.1f  |  NeuralNet: $learned%5.1f")
}
nn.close()

// 4. Play the live dodging game with mode = "rule" vs. mode = "nn"
// CarDodgeGame.play(mode = "nn", modelFile = resolvedPath("models/car_driver.params"))
