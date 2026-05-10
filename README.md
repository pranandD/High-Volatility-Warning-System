# Nifty 50 Volatility Warning System

A machine learning model that predicts high-volatility windows in the Nifty 50 index before they happen. The idea is simple: if a trading bot knows a volatile period is coming, it can pause itself instead of getting caught in erratic price swings.

The entire model — sigmoid, cost function, gradient descent, normalization, evaluation — is written from scratch using only NumPy. No sklearn, no TensorFlow.

---

## The Problem

Algorithmic trading bots struggle during sudden volatility spikes. A bot that works well in normal conditions can rack up losses in minutes during an unusual market panic. This model acts as a circuit breaker — it watches the market every 5 minutes and raises a warning flag when the next hour is likely to be abnormally volatile.

---

## How It Works

**Defining a spike:** If the volatility of the next hour is more than 1.5x the average volatility of the previous trading day, that window is labeled as dangerous (target = 1).

**Features used:**

| Feature | What it captures |
|---|---|
| `returns` | Period-to-period % price change |
| `volatility_per_hour` | Rolling 1hr std of returns (12 × 5min periods) |
| `baseline_volatility` | Rolling daily mean of hourly volatility |
| `vol_ratio` | Current vol ÷ baseline — how abnormal is right now? |
| `abs_return` | Absolute return size — big moves in either direction signal risk |
| `minutes_since_open` | Time of day — volatility clusters at open and close |

**Training setup:**
- 60 days of 5-minute Nifty 50 data (~4200 rows after feature engineering)
- Chronological 80/20 train/test split — no random shuffling, this is time series data
- Z-score normalization fitted on train set only, applied to both (no data leakage)
- 5000 iterations of gradient descent, learning rate α = 0.1

---

## What's Built From Scratch

```
sigmoid()               →  maps linear output to probability
compute_cost()          →  vectorized binary cross-entropy loss
compute_gradient()      →  vectorized partial derivatives
gradient_descent()      →  iterative parameter optimization
train_test_split_time() →  chronological split
threshold_scan()        →  precision/recall tradeoff at each threshold
get_metrics()           →  TP, TN, FP, FN, Precision, Recall, F1
```

---

## Results

At threshold = 0.40:

| Metric | Train | Test |
|---|---|---|
| Recall | 72.3% | 68.0% |
| Precision | 68.2% | 56.1% |
| F1 Score | 70.2% | 61.5% |

The ~4% train/test gap is small enough that the model is generalizing, not memorizing.

For a warning system, recall is the priority — missing a spike is worse than a false alarm. At 68% recall, the model catches roughly 2 out of every 3 real volatility spikes on data it has never seen.

The model assigns probabilities of 0.52–0.59 to actual spike candles and below 0.03 to normal candles, confirming it has genuinely learned to separate the two conditions rather than just guessing.

---

## How to Run

```bash
pip install numpy pandas matplotlib yfinance
```

```bash
jupyter notebook volatility_model.ipynb
```

Run all cells top to bottom. The notebook fetches the latest 60 days of Nifty 50 data automatically so results will vary slightly depending on when you run it.

---

## Project Structure

```
volatility_model.ipynb   # full pipeline: data → features → train → evaluate
README.md
```

---

## Lessons Learned

A few things that tripped me up along the way:

- **yfinance returns zero Volume for indices** like ^NSEI — only individual stocks report volume. Had to drop the feature entirely.
- **5-minute data is capped at 60 days** by Yahoo Finance — can't go further back with this interval.
- **Random train/test split on time series is wrong** — you end up training on future data to predict the past. Chronological split is the only honest way.
- **Accuracy is a useless metric with class imbalance** — only 14% of samples are spikes, so a model that always predicts "safe" gets 86% accuracy while catching zero spikes. Recall is what matters.
- **Logistic regression is a linear model** — it can't learn interaction effects between features.
- **log(0) crashes training silently** — clipping sigmoid outputs with np.clip 
before passing them to the cost function is non-negotiable.
- **Feature scaling must happen after the split not before** — fitting normalization on the full dataset leaks test statistics into training.
- **With a 14% spike rate the model needs a lower trigger** — scanning thresholds from 0.05 to 0.55 and picking based on recall rather than accuracy was the right call.

---

## What's Next

- Try a small neural network with one hidden layer on the same features

- Backtest the warning system on a simulated trading strategy to measure P&L impact
