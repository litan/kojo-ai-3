// Lab 07 (Grade 7): Real Datasets & Visual Storytelling (Nutri-Quest)
// #include /dataframe.kojo

cleari()
clearOutput()

val df = readCsv(resolvedPath("data/nutri-quest-snacks.csv"))
println(s"Loaded ${df.length} snacks:")
df.describe()

// 1. Filter snacks with more than 20 g of sugar
val sugar = df.intColumn("Sugar_g")
val highSugar = df.where(sugar.isGreaterThan(20))
println("\nHigh-sugar snacks (> 20g):")
println(highSugar)

// 2. Plot Sugar vs. Protein scatter chart
val protein = df.intColumn("Protein_g")
val chart = scatterChart(
    "Nutri-Quest: Sugar vs. Protein",
    "Sugar (g)", "Protein (g)",
    sugar.asDoubleSeq, protein.asDoubleSeq
)
drawChart(chart)

// Try next: drawChart(df.columns(Seq("Category")).makeBarChart())
// Try next: drawChart(df.columns(Seq("Rating")).makePieChart())
