# Topological Market Regimes & Neural Markov Dynamics

**Author:** Rithik Vazzalwar

This project tracks how the geometric shape of stock market price movements changes from week to week. Instead of just looking at whether prices went up or down, we turn two-week windows of hourly **SPY** returns into 3D point clouds, measure the "loops" inside those shapes using **Topological Data Analysis (TDA)**, and train a neural network to predict how the market transitions between these shapes over time.

📄 **[Read the Full Paper (PDF)](paper/Math614Paper.pdf)**

---

## How It Works (Step by Step)

1. **Collect Market Data:** Pull two years of hourly prices and trading volume for **SPY** (S&P 500 ETF) and the **VIX** (volatility index) using `yfinance`.
2. **Build 3D Point Clouds:** Split the hourly returns into overlapping two-week windows (70 trading hours, stepping forward 1 week at a time) and convert each window into a 3D point cloud using **Takens Time-Delay Embeddings**.
3. **Measure Loops (Persistent Homology):** Use `ripser` to find closed loops ($H_1$ features) in each point cloud and summarize each week with four numbers:
   * **Max Persistence:** Strength of the single biggest loop.
   * **Total Persistence:** Combined strength of all loops.
   * **Persistence Entropy:** How evenly loop lifetimes are spread out.
   * **Loop Count:** Total number of loops found.
4. **Group into 4 Market Regimes:** Use $k$-means clustering to group all weekly shapes into **4 distinct topological states** ($s_0, s_1, s_2, s_3$).
5. **Predict Weekly Transitions:** Train a PyTorch neural network (conditioned on the current state and 5 market indicators) to output a $4 \times 4$ transition probability matrix showing the odds of moving from any state this week to any state next week.

---

## Key Findings

* **Four Distinct Market Shapes ($p < 10^{-5}$):**
  * **State $s_0$ (Dominant Cycle):** Driven by one strong, recurring intraday cycle (`20.35` loops on average) during moderate volatility (`13.96%`).
  * **State $s_1$ (Transitional):** Moderate loop activity (`16.05` loops) during mild upward weeks (`+0.99%` return).
  * **State $s_2$ (Crisis / Sharp Trend):** Fewest loops (`11.33` loops) and lowest entropy (`2.050`). Sharp selloffs stretch the point cloud into an open line instead of closed circles, lining up with the highest volatility (`18.49%`), highest VIX (`21.62`), and worst drawdowns (`-3.64%`).
  * **State $s_3$ (Calm Multi-Loop):** Most loops (`26.89` loops) and highest entropy (`2.960`). Quiet, bouncing markets trace dense circles, lining up with the lowest volatility (`12.37%`) and strongest gains (`+1.50%`).
* **Real Out-of-Sample Predictability:** On unseen test weeks, the model achieves a Negative Log-Likelihood (NLL) of **`1.0565`**, beating a random 4-state guess (`ln(4) = 1.3863`).
* **Actual Price Swings Matter Most:** Permutation importance shows that **realized volatility** (`+0.0989` $\Delta$ NLL) and **max drawdown** (`+0.0963` $\Delta$ NLL) drive transitions far more than forward-looking **VIX** (`+0.0140` $\Delta$ NLL).
* **Turbulence Increases Next-Week Uncertainty:** Higher realized volatility correlates positively with transition row entropy ($r = +0.571, \; p = 0.0012$), meaning chaotic weeks scramble intraday patterns and make next week's shape harder to pin down.
* **Strong State Memory:** Knowing this week's topological state shifts next week's transition probabilities by **`25.1%` on average** (peaking at `43.7%`), and during stressed weeks the model predicts a **`92.5%` chance** of staying trapped in the crisis state ($s_2 \rightarrow s_2$).

---

## Repository Layout

```text
├── README.md                        # Project summary and setup guide
├── requirements.txt                 # Python libraries needed to run the code
├── paper/
│   ├── main.tex                     # LaTeX source code for the paper
│   ├── Math614Paper.pdf             # Compiled final PDF
│   ├── PointCloud.png               # Example 3D time-delay point cloud
│   └── PersistenceDiagram.png       # Example H0/H1 persistence diagram
└── notebooks/
    └── tda_markov_pipeline.ipynb    # Full Python pipeline (data, TDA, clustering, PyTorch)
```

## Quick Start

1. **Clone the repo:**
```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
```
3. **Install Dependencies:**
```bash
  pip install -r requirements.txt
```
3. **Run the Notebook**  
  Open `notebooks/tda_markov_pipeline.ipynb` in Jupyter Notebook or VSCode and run all cells from top to bottom.

## References

* **Takens, F. (1981).** Detecting strange attractors in turbulence. In D. Rand & L.-S. Young (Eds.), *Dynamical Systems and Turbulence, Warwick 1980* (Vol. 898, pp. 366–381). Springer. https://doi.org/10.1007/BFb0091924
* **Dakurah, S., & Cisewski-Kehe, J. (2026).** A subsequence approach to topological data analysis for irregularly-spaced time series. *Journal of Applied and Computational Topology*, 10(4), Article 29. https://doi.org/10.1007/s41468-026-00257-9
* **Rovirosa, J., & Schmolze, J. (2026).** Learning time-inhomogeneous Markov dynamics in financial time series via neural parameterization. *arXiv preprint* [arXiv:2605.04690](https://arxiv.org/pdf/2605.04690).
* **Carlsson, G., & Vejdemo-Johansson, M. (2021).** *Topological Data Analysis with Applications*. Cambridge University Press.
