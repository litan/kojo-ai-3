// #include /dataframe.kojo
import net.kogics.kojo.ml._

implicit class RichLinearRegression(reg: LinearRegression) {
    def plotFit(title: String, compareFn: Option[(String, Double => Double)] = None): Unit =
        drawChart(reg.buildFitChart(title, compareFn))
}
implicit class RichKMeans(model: KMeans) {
    def plotClusters(title: String): Unit = drawChart(model.buildClusterChart(title))
}
