// Lab 08 (Grade 7): Hand-Coded Formula vs. Learned Regression
// #include /dataframe.kojo
// #include /ml.kojo
// #include /netlib.kojo

cleari()
clearOutput()

val df = readCsv(resolvedPath("data/crop-rainfall-yield.csv"))

// 1. Your hand-guessed rule first!
def myGuess(rain: Double): Double = 2.0 * rain + 200.0
val guessRmse = rmseOf(df, "Rainfall_mm", "Yield_kg", myGuess)
println(f"Hand-guess RMSE: $guessRmse%.2f kg")

// 2. Now let LinearRegression learn the best slope & intercept from data
val reg = LinearRegression.fit(df, xCol = "Rainfall_mm", yCol = "Yield_kg")
println(f"Learned rule: y = ${reg.slope}%.3f * x + ${reg.intercept}%.2f")
println(f"Learned RMSE: ${reg.rmse}%.2f kg  |  Predicted at 450mm: ${reg.predict(450)}%.1f kg")

reg.plotFit("Monsoon Rainfall vs. Crop Yield", compareFn = Some(("My Guess", myGuess)))

// Part B (Curved Data): Switch CSV to "data/plant-growth-curve.csv" (Sunlight_hrs, Growth_cm)
// and compare LinearRegression against: val nn = new NeuralNet(4); nn.visualize()
