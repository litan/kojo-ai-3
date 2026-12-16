// Lab 09 (Grade 7): Classification vs. Clustering (Garden Leaves)
// #include /dataframe.kojo
// #include /ml.kojo

cleari()
clearOutput()

val df = readCsv(resolvedPath("data/garden-leaves.csv"))

// PART A: SUPERVISED CLASSIFICATION (uses the Species label)
val mysteryLeaf = Array(21.0, 20.0) // Remember Grade 6 Challenge 19?
for (k <- Seq(1, 3, 5, 7)) {
    val knn = KNNClassifier.fit(df, Seq("Length_mm", "Width_mm"), "Species", k = k)
    println(s"k = $k  ->  Mystery leaf (21, 20) predicted as: ${knn.predict(mysteryLeaf)}")
}

// PART B: UNSUPERVISED CLUSTERING (ignores the Species column completely!)
val km = KMeans.fit(df, xCol = "Length_mm", yCol = "Width_mm", k = 3, seed = 42)
println("\nDiscovered cluster centers (Length_mm, Width_mm):")
km.centroids.zipWithIndex.foreach { case ((cx, cy), idx) =>
    println(f"  Cluster $idx: ($cx%.1f, $cy%.1f)")
}
km.plotClusters("Unlabelled Garden Leaves: K-Means (k = 3)")
