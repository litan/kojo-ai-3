// Lab 03 (Grade 6): Learning by Rewards & Penalties (Reinforcement Learning)
// #include /rl-playground.kojo

cleari()
clearOutput()

// --- TWEAK THESE SETTINGS ---
val episodes = 60         // Try: 5 (beginner), 30, 60, 100 (expert!)
val trapPenalty = -10     // Try: -10 (danger!) vs. -1 (cheap shortcut?)
val exploreChance = 0.25  // Try: 0.05 (cautious) vs. 0.50 (curious)
val mapName = "treasure"  // Try: "treasure", "bridge", "detour"

// Watch 1 Episode -> Train -> Test Best Path (click cells to toggle walls/traps!)
GridWorldRLApp.run(
    mapName = mapName,
    episodes = episodes,
    trapPenalty = trapPenalty,
    exploreChance = exploreChance,
    seed = 42
)
