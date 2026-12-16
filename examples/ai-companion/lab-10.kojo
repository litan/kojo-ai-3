// Lab 10 (Grade 7): The Live Bias & Fairness Lab
// #include /dataframe.kojo
// #include /ml.kojo
// #include /faceid.kojo

cleari()
clearOutput()

// PART A: SKEWED vs. BALANCED DATA (works on every PC, no webcam needed)
val testDf     = readCsv(resolvedPath("data/sports-trials-test.csv"))
val skewedDf   = readCsv(resolvedPath("data/sports-trials-skewed.csv"))
val balancedDf = readCsv(resolvedPath("data/sports-trials-balanced.csv"))
val features   = Seq("Sprint_sec", "Endurance_min")

val skewedModel = KNNClassifier.fit(skewedDf, features, "Selected", k = 5)
println("=== MODEL TRAINED ON SKEWED DATA ===")
skewedModel.printGroupReport(testDf, groupCol = "School_Type")

val fairModel = KNNClassifier.fit(balancedDf, features, "Selected", k = 5)
println("\n=== MODEL TRAINED ON BALANCED DATA ===")
fairModel.printGroupReport(testDf, groupCol = "School_Type")

// PART B (Optional / Photo-Folder or Webcam): Face Verification Threshold Test
// val threshold = 0.90f // Try: 0.75f, 0.85f, 0.90f, 0.95f
// FaceVerifier.comparePhotoPairs(resolvedPath("photos/face_pairs"), threshold)
