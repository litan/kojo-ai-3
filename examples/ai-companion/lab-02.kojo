// Lab 02 (Grade 6): Finding Hidden Groups Without Labels (Unsupervised Learning)
// #include /cluster-playground.kojo

cleari()
clearOutput()

// --- TWEAK THESE TWO SETTINGS ---
val k = 3                     // Try: 2, 3, 4, or 5 groups!
val preset = "mystery-leaves" // Try: "mystery-leaves", "rings", "blank"

// Click canvas to add unlabelled dots; press Step / Run All / New Random Start
ClusterPlaygroundApp.run(
    k = k,
    preset = preset,
    seed = 42
)
