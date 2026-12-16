// Lab 06 (Grade 6): Creative AI & Responsible Creators (Neural Style Transfer)
// #include /nst.kojo

cleari()
clearOutput()
setBackground(black)

// --- TWEAK STYLE IMAGE AND BLEND STRENGTH ---
val contentImage = resolvedPath("photos/my_rangoli.png") // Try your Grade 6 PNG!
val styleImage   = resolvedPath("styles/wave.png")       // Try: sketch.png, oil_painting.png, ramana-mandala.png
val alpha        = 0.80f                                 // Try: 0.25f, 0.60f, 0.95f

val style = new NeuralStyleFilter(
    resolvedPath("models/nst_model_pt"),
    styleImage,
    alpha
)

val original = Picture.image(contentImage)
val stylized = original.withEffect(style)

val collage = picColCentered(
    stylized,
    Picture.vgap(10),
    picRowCentered(original, Picture.hgap(10), Picture.image(styleImage))
).withScaling(0.6)

drawCentered(collage)
