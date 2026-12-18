// Lab 03 (Grade 6): Learning by Rewards & Penalties (Reinforcement Learning)
// #include /rl-playground.kojo

cleari()
clearOutput()

// --- TWEAK THESE SETTINGS ---
val episodes = 10          // Try: 5 (beginner), 10, 30, 60 (expert!)
val puddlePenalty = -10    // Try: -10 (danger!) vs. -1 (cheap shortcut?)
val wallPenalty = -3       // Try: -1 (mild bump) vs. -5 (avoid walls faster!)
val exploreChance = 0.25   // Try: 0.05 (cautious) vs. 0.50 (curious)
val mapName = "treasure"   // Try: "treasure", "bridge", "detour"

// Step 1 Move / Watch 1 Episode -> Train (+10) -> Test Best Path (click cells to toggle walls/puddles!)
GridWorldRLApp.run(
    mapName = mapName,
    episodes = episodes,
    puddlePenalty = puddlePenalty,
    wallPenalty = wallPenalty,
    exploreChance = exploreChance,
    seed = 42
)
