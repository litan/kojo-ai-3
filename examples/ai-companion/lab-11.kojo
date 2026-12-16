// Lab 11 (Grade 8): Garbage In, Garbage Out — Data Cleaning & Honest Accuracy
// #include /dataframe.kojo
// #include /ml.kojo

cleari()
clearOutput()

val raw = readCsv(resolvedPath("data/smart-irrigation-messy.csv"))
println(s"Raw rows loaded: ${raw.length}")
raw.describe()

// Clean the 3 planted sensor problems: missing cells, duplicates, impossible values
val clean = raw
    .dropMissing()
    .dropDuplicates()
    .filterRange("Moisture", 0.0, 100.0)
    .filterRange("Temp_C", 0.0, 60.0)
    .filterRange("Humidity", 0.0, 100.0)

println(s"\nClean rows remaining: ${clean.length}")

val (train, test) = trainTestSplit(clean, trainRatio = 0.8, seed = 42)
val features = Seq("Moisture", "Temp_C", "Humidity")

// Try k = 1 (memorizes training data!) vs. k = 5
val k = 5
val clf = KNNClassifier.fit(train, features, "WaterNeeded", k = k)

println(f"\nTrain Accuracy (k=$k): ${clf.accuracy(train) * 100}%.1f%%")
println(f"Test  Accuracy (k=$k): ${clf.accuracy(test) * 100}%.1f%% (unseen rows)")
clf.printConfusionTable(test)
