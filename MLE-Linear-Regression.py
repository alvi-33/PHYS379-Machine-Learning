"""
MLE LINEAR REGRESSION FOR STOCK RETURN PREDICTION

Predicts one-day-ahead log returns using Maximum Likelihood Estimation.

CONTENTS — stole samir's idea (might need changing but should be generally right)

Line  41    Imports
Line  53    Settings — change ticker / dates here
Line  60    Download data from Yahoo Finance
Line  72    Compute daily log returns
Line  79    Feature engineering (lags, moving avgs, volatility, momentum, volume)
Line  95      rolling_momentum() helper function defined here
Line  117   Feature list — swap features in/out here to experiment
Line  127   Build X (feature matrix) and y (target vector)
Line  141   80/20 chronological train/test split
Line  155   negative_log_likelihood() — the MLE objective function
Line  200   Optimisation — fitting the model via L-BFGS-B
Line  221   Predictions and residuals
Line  230   evaluate() helper — MAE, RMSE, Directional Accuracy
Line  246   Baseline models (zero, mean, previous return)
Line  260   Diagnostic tests (Ljung-Box, Durbin-Watson, Breusch-Pagan)
Line  282   Plot 1  — Closing price + train/test split shading
Line  298   Plot 2  — Daily log returns time series
Line  310   Plot 3  — Actual vs predicted returns (test set)
Line  323   Plot 4  — Predicted vs actual scatter with OLS line
Line  339   Plot 5  — Residuals over time with +/-1s/+/-2s bands
Line  353   Plot 6  — Return distribution histogram + Normal fit
Line  368   Plot 7  — Residual distribution histogram + Normal fit
Line  382   Plot 8  — Q-Q plot of residuals
Line  390   Plot 9  — ACF of residuals
Line  400   Plot 10 — Coefficient bar chart
Line  413   Plot 11 — Reconstructed predicted price vs actual price (full period)
Line  445   full_metrics() helper + summary results table
Line  472   EXTENSIONS (commented out) — Student-t, Bootstrap CI,
              Walk-Forward, GARCH, OLS comparison

"""


import yfinance as yf           # pulls stock data straight from Yahoo Finance
import pandas as pd             # DataFrames — basically Excel but in Python
import numpy as np              # fast maths on arrays
import matplotlib.pyplot as plt # all the plotting
from scipy.optimize import minimize          # the thing that actually minimises our NLL
from scipy.stats import norm                 # normal distribution — need this for the fit lines on histograms
from statsmodels.stats.diagnostic import acorr_ljungbox  # Ljung-Box autocorrelation test
from statsmodels.stats.stattools import durbin_watson    # another autocorrelation check
import statsmodels.api as sm                             # Q-Q plots and ACF plots live here


# change these to try a different stock or time window
ticker     = "AAPL"
start_date = "2016-03-17"
end_date   = "2026-03-17"


# grab the daily price data — auto_adjust sorts out splits and dividends automatically
# prices reflect what you'd have actually made
data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

# newer yfinance sometimes gives back ("Close", "AAPL") style column names — this flattens them to just "Close"
data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]

print("First rows:"); print(data.head())
print("Last rows:");  print(data.tail())


# log return = log(today's price / yesterday's price)
# we use log returns instead of raw prices because they're roughly normally distributed

data["log_return"] = np.log(data["Close"] / data["Close"].shift(1))
data = data.dropna(subset=["log_return"])  # first row has no "yesterday" so just ditch it


# every feature below is shifted at least 1 day into the past
# that's crucial — if we used today's data to predict today we'd be cheating (look-ahead bias)

data["lag1"] = data["log_return"].shift(1)   # what did the stock do yesterday
data["lag2"] = data["log_return"].shift(2)   # two days ago
data["lag3"] = data["log_return"].shift(3)   # three days ago
data["lag5"] = data["log_return"].shift(5)   # a week ago

# rolling average of returns over the last N days — gives a sense of recent trend direction
# .shift(1) at the end makes sure today's return isn't included in today's feature
data["ma5"]  = data["log_return"].rolling(window=5).mean().shift(1)
data["ma10"] = data["log_return"].rolling(window=10).mean().shift(1)
data["ma20"] = data["log_return"].rolling(window=20).mean().shift(1)

# rolling standard deviation — how choppy has it been lately?
# volatility tends to cluster so this actually helps predict the next return
data["vol5"]  = data["log_return"].rolling(window=5).std().shift(1)
data["vol10"] = data["log_return"].rolling(window=10).std().shift(1)

def rolling_momentum(returns, window=14):
    # split returns into just the positive days and just the negative days
    up   = returns.clip(lower=0)   # zeroes out the down days, keeps up days as-is
    down = returns.clip(upper=0)   # zeroes out the up days, keeps down days as-is
    avg_up   = up.rolling(window).mean()    # average gain over the window
    avg_down = down.rolling(window).mean()  # average loss (will be negative or zero)
    # net momentum: positive = more gains than losses recently, negative = the opposite
    return (avg_up + avg_down).shift(1)     # shift so we don't accidentally leak today's data

data["momentum14"] = rolling_momentum(data["log_return"], window=14)

# how unusual is today's volume compared to the last 10 days?
# big volume spikes often go hand-in-hand with large price moves
data["vol_ratio"] = (
    data["Volume"] / data["Volume"].rolling(window=10).mean().shift(1) - 1
)

data = data.dropna()  # rolling windows create NaNs at the start of the series — bin them all at once


# this is the list of features going into the model
# try commenting some out or swapping them to see what happens to accuracy
feature_cols = [ "lag1", "lag2", #"lag3",
                "ma5", "ma10", #"ma20",
                 "vol5", "vol10",
                #"momentum14",
                #"vol_ratio",
]


# X is our feature matrix — each row is one trading day, each column is one feature
X = data[feature_cols].copy()
X.insert(0, "intercept", 1.0)  # column of 1s so the model can learn a baseline offset (intercept)

""" y is what we're trying to predict — the next day's log return
    because all features are already shifted back by 1+ days, data["log_return"] here
    is effectively the *next* day's return relative to those features — one day ahead """
y = data["log_return"].copy()

X_values = X.values   # convert to plain numpy arrays — matrix maths is much faster this way
y_values = y.values


# split at the 80% point going chronologically — older data trains the model, newer data tests it
# never shuffle a time series for this split — that would let future data leak into training
split_index = int(0.8 * len(data))

X_train = X_values[:split_index]
X_test  = X_values[split_index:]
y_train = y_values[:split_index]
y_test  = y_values[split_index:]

dates_train = data.index[:split_index]
dates_test  = data.index[split_index:]

print(f"\nTraining: {len(y_train)} days  ({dates_train[0].date()} to {dates_train[-1].date()})")
print(f"Testing:  {len(y_test)} days  ({dates_test[0].date()} to {dates_test[-1].date()})")


def negative_log_likelihood(params, X, y):
    """
    This is the function the optimiser minimises.

    We assume each return follows a Normal distribution:
        y_t ~ N(X_t @ beta,  sigma^2)

    The log-likelihood for all n observations is:
        log L = -n/2 * log(2pi) - n*log(sigma) - 1/(2*sigma^2) * sum((y - X@beta)^2)

    Minimising the *negative* of that is the same as maximising likelihood
    — which is exactly what MLE means.

    We optimise log(sigma) rather than sigma directly so the optimiser
    can never accidentally try a negative sigma value.
    """
    beta      = params[:-1]        # every element except the last = regression coefficients
    log_sigma = params[-1]         # last element = log(sigma) — keeps sigma strictly positive
    sigma     = np.exp(log_sigma)  # recover the actual sigma

    mu        = X @ beta           # predicted return for each day (weighted sum of features)
    residuals = y - mu             # how wrong the model was on each day
    n         = len(y)

    # three parts of the Gaussian NLL:
    # 1) constant term — doesn't depend on params but included for completeness
    # 2) penalises large sigma — don't want to just explain everything with huge uncertainty
    # 3) penalises large residuals — the squared error term scaled by sigma
    nll = (
        0.5 * n * np.log(2 * np.pi)
        + n * np.log(sigma)
        + 0.5 * np.sum((residuals / sigma) ** 2)
    )
    return nll


n_features = X_train.shape[1]  # number of columns in X (all features plus the intercept)

# starting guess: all betas = 0, sigma = standard deviation of training returns
# a sensible starting point helps the optimiser converge faster
initial_params = np.zeros(n_features + 1)
initial_params[-1] = np.log(np.std(y_train))  # initialise log(sigma) not sigma

# L-BFGS-B is a gradient-based optimiser that approximates the curvature of the objective
# it's efficient and works well for smooth problems like this NLL
result = minimize(
    negative_log_likelihood,
    x0=initial_params,
    args=(X_train, y_train),
    method="L-BFGS-B"
)

if not result.success:
    print("WARNING: optimiser may not have converged:", result.message)

estimated_params = result.x
beta_hat  = estimated_params[:-1]         # the fitted coefficient for each feature
sigma_hat = np.exp(estimated_params[-1])  # the fitted noise level (residual std dev)

print("\nFitted MLE coefficients:")
for name, val in zip(X.columns, beta_hat):
    print(f"  {name:>15s}: {val:+.6f}")
print(f"  {'sigma':>15s}:  {sigma_hat:.6f}")


# predicted return = features dotted with coefficients — just a weighted sum
y_pred_test  = X_test  @ beta_hat
y_pred_train = X_train @ beta_hat

# residual = actual minus predicted — want these to look like random noise
# any systematic pattern left in the residuals means the model missed something
residuals_test  = y_test  - y_pred_test
residuals_train = y_train - y_pred_train


def evaluate(y_true, y_pred, name):
    """prints MAE, RMSE and directional accuracy — call this on any set of predictions"""
    mae  = np.mean(np.abs(y_true - y_pred))
    mse  = np.mean((y_true - y_pred) ** 2)      
    rmse = np.sqrt(mse)                         
    average_return = np.mean(y_true)
    percentage_error = (rmse / (np.std(y_true)+1e-8)) * 100
    da   = np.mean(np.sign(y_true) == np.sign(y_pred))
    print(f"\n  {name}")
    print(f"MAE:                  {mae:.6f}")
    print(f"MSE:                  {mse:.6f}") 
    print(f"RMSE:                 {rmse:.6f}")
    print(f"Average Return:       {average_return:.6f}")
    print(f"Directional Accuracy: {da:.4f}  ({da*100:.2f}%)")
    print(f"Percentage Error:     {percentage_error:.2f}%")
    return mae, rmse, da

print("\n Model")
mae, rmse, da = evaluate(y_test, y_pred_test, "MLE Linear Regression (test set)")


# baselines are the dumbest possible guesses — if the model can't beat these it's not worth much (spoiler: it's worth a tiny tiny bit)
y_zero    = np.zeros_like(y_test)                                   # just predict zero every single day
y_mean_bl = np.full_like(y_test, np.mean(y_train))                 # predict the training average every day
y_prev    = data["log_return"].shift(1).iloc[split_index:].values  # predict today = yesterday (random walk)

print("\n--- Baselines ---")
evaluate(y_test, y_zero,    "Always zero")
evaluate(y_test, y_mean_bl, "Always training mean")
evaluate(y_test, y_prev,    "Previous day's return")


print("\n Diagnostic Tests")

# Ljung-Box: are the residuals autocorrelated up to lag 10?
# p-value > 0.05 means we can't reject "residuals look like white noise" — which is what we want
lb = acorr_ljungbox(residuals_test, lags=[10], return_df=True)
print("\nLjung-Box (lag 10):"); print(lb)

# Durbin-Watson: specifically checks lag-1 autocorrelation
# 2.0 is perfect, below 1.5 means positive autocorrelation, above 2.5 means negative
dw = durbin_watson(residuals_test)
print(f"\nDurbin-Watson: {dw:.4f}  (2.0 is ideal)")

# Breusch-Pagan: does the variance of residuals change with the features?
# if it does that's heteroscedasticity — the constant-sigma assumption is broken
from statsmodels.stats.diagnostic import het_breuschpagan
bp = het_breuschpagan(residuals_test, X_test)
print("\nBreusch-Pagan (heteroscedasticity):")
for label, val in zip(["LM stat", "LM p-value", "F stat", "F p-value"], bp):
    print(f"  {label}: {val:.4f}")


# PLOT 1 — full price history with the train/test boundary marked
# everything left of the dashed line is training data, everything right is the unseen test period
plt.figure(figsize=(12, 6))
plt.plot(data.index, data["Close"], label="Close Price")
plt.axvline(data.index[split_index], color="red", linestyle="--",
            label=f"Train/Test Split ({data.index[split_index].date()})")
plt.fill_betweenx([data["Close"].min(), data["Close"].max()],
                  data.index[0], data.index[split_index - 1],
                  alpha=0.07, label="Training region")
plt.title(f"{ticker} Closing Price with Train/Test Split")
plt.xlabel("Date"); plt.ylabel("Price (USD)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot1_price_split.png", dpi=150); plt.show()


# PLOT 2 — raw log returns across the whole period
# notice how the spiky volatile periods cluster together — that's volatility clustering
# it's one reason a constant-sigma model won't be perfect
plt.figure(figsize=(12, 6))
plt.plot(data.index, data["log_return"])
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.title(f"{ticker} Daily Log Returns")
plt.xlabel("Date"); plt.ylabel("Log Return")
plt.grid(True); plt.tight_layout()
plt.savefig("plot2_log_returns.png", dpi=150); plt.show()


# PLOT 3 — predicted vs actual returns on the test set
# don't expect perfect tracking — returns are mostly noise
# the key thing to look for is whether the signs line up more often than not
plt.figure(figsize=(12, 6))
plt.plot(dates_test, y_test,      label="Actual Returns")
plt.plot(dates_test, y_pred_test, label="Predicted Returns")
plt.axhline(0, color="black", linewidth=0.6, linestyle="--")
plt.title(f"{ticker} Actual vs Predicted Returns (Test Set)")
plt.xlabel("Date"); plt.ylabel("Log Return")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot3_actual_vs_predicted.png", dpi=150); plt.show()


# PLOT 4 — scatter of predicted (x-axis) vs actual (y-axis)
# ideally all the dots cluster tightly around the 45-degree dashed line
# the OLS fit line shows the actual trend — slope < 1 means the model is undershooting big moves
plt.figure(figsize=(6, 6))
plt.scatter(y_pred_test, y_test, alpha=0.3, s=10)
lims = [min(y_pred_test.min(), y_test.min()), max(y_pred_test.max(), y_test.max())]
plt.plot(lims, lims, "r--", linewidth=1.2, label="Perfect prediction line")
m, b = np.polyfit(y_pred_test, y_test, 1)  # fit a straight line through the scatter cloud
xline = np.linspace(lims[0], lims[1], 200)
plt.plot(xline, m * xline + b, linewidth=1.5, label=f"OLS fit (slope={m:.2f})")
plt.title("Predicted vs Actual Returns (Test Set)")
plt.xlabel("Predicted Return"); plt.ylabel("Actual Return")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot4_scatter.png", dpi=150); plt.show()


# PLOT 5 — residuals over time with shaded sigma bands
# if the model were perfect these would be flat random noise centred on zero
# wide swings outside the bands show where the model really struggled
plt.figure(figsize=(12, 6))
plt.plot(dates_test, residuals_test, label="Residuals")
plt.axhline(0, color="red", linewidth=0.8, linestyle="--")
plt.axhspan(-2 * sigma_hat,  2 * sigma_hat, alpha=0.10, label="±2σ")
plt.axhspan(-sigma_hat,      sigma_hat,     alpha=0.20, label="±1σ")
plt.title(f"{ticker} Test Residuals Over Time")
plt.xlabel("Date"); plt.ylabel("Residual")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot5_residuals.png", dpi=150); plt.show()


# PLOT 6 — distribution of actual log returns with a fitted Normal curve on top
# the tails being fatter than the Normal curve is really common in stock data
# that fat-tail mismatch is one of the core limitations of Gaussian MLE
plt.figure(figsize=(10, 6))
plt.hist(data["log_return"], bins=60, density=True, label="Observed returns")
mu_fit, sigma_fit = norm.fit(data["log_return"])  # fit mu and sigma of a Normal to the data
x_line = np.linspace(data["log_return"].min(), data["log_return"].max(), 300)
plt.plot(x_line, norm.pdf(x_line, mu_fit, sigma_fit),
         "r-", linewidth=2, label=f"Normal fit  mu={mu_fit:.4f}, sigma={sigma_fit:.4f}")
plt.title(f"{ticker} Distribution of Daily Log Returns")
plt.xlabel("Log Return"); plt.ylabel("Density")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot6_return_dist.png", dpi=150); plt.show()


# PLOT 7 — same idea but for the test-set residuals
# if the model is doing its job, residuals should look even more Normal than raw returns
# fat tails here mean the model is underestimating how extreme some moves really are
plt.figure(figsize=(10, 6))
plt.hist(residuals_test, bins=50, density=True, label="Test residuals")
mu_res, sigma_res = norm.fit(residuals_test)
x_line = np.linspace(residuals_test.min(), residuals_test.max(), 300)
plt.plot(x_line, norm.pdf(x_line, mu_res, sigma_res),
         "r-", linewidth=2, label=f"Normal fit  mu={mu_res:.4f}, sigma={sigma_res:.4f}")
plt.title(f"{ticker} Test Residual Distribution")
plt.xlabel("Residual"); plt.ylabel("Density")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot7_residual_dist.png", dpi=150); plt.show()


# PLOT 8 — Q-Q plot: if residuals were perfectly Normal every dot would sit on the red line
# the S-curve at the ends is the fat-tail signature — almost always shows up with stock data
sm.qqplot(residuals_test, line="45", fit=True)
plt.title("Q-Q Plot of Test Residuals")
plt.grid(True); plt.tight_layout()
plt.savefig("plot8_qqplot.png", dpi=150); plt.show()


# PLOT 9 — ACF of residuals: are today's residuals correlated with past ones?
# all bars should sit inside the shaded confidence bands — if they don't, there's still structure the model missed (need to find out why the first one is super irregular)
sm.graphics.tsa.plot_acf(residuals_test, lags=30)
plt.title("ACF of Test Residuals")
plt.xlabel("Lag (days)"); plt.ylabel("Autocorrelation")
plt.grid(True); plt.tight_layout()
plt.savefig("plot9_acf.png", dpi=150); plt.show()


# PLOT 10 — how big is each coefficient and which way does it push the prediction?
# positive bars push the prediction up, negative push it down
# intercept is skipped — it's just an offset, not an actual signal
plt.figure(figsize=(10, 6))
names  = list(X.columns[1:])   # skip the intercept column
coeffs = beta_hat[1:]           # skip the intercept coefficient
plt.bar(names, coeffs)
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Estimated Regression Coefficients")
plt.xlabel("Feature"); plt.ylabel("Coefficient Value")
plt.xticks(rotation=30, ha="right")
plt.grid(True); plt.tight_layout()
plt.savefig("plot10_coefficients.png", dpi=150); plt.show()


# PLOT 11 — reconstruct predicted price paths for the whole dataset and compare to actual
# we build two separate predicted paths: one for training, one for test
# each path starts from the first actual price in that period and compounds predicted log returns
# the dashed vertical line marks where training ends and the unseen test period begins

# training predicted path 
# start from the actual first price in training and compound the training predictions
train_start_price = float(data["Close"].iloc[0])
predicted_prices_train = np.array([
    train_start_price * np.exp(np.cumsum(y_pred_train[:i+1])[-1])
    for i in range(len(y_pred_train))
])

# test predicted path
# start from the last actual price before the test window so the two paths join up cleanly
test_start_price = float(data["Close"].iloc[split_index - 1])
predicted_prices_test = np.array([
    test_start_price * np.exp(np.cumsum(y_pred_test[:i+1])[-1])
    for i in range(len(y_pred_test))
])

plt.figure(figsize=(12, 6))
plt.plot(data.index,  data["Close"].values,    label="Actual Price")
plt.plot(dates_train, predicted_prices_train,  label="Predicted Price (Train)")  # in-sample
plt.plot(dates_test,  predicted_prices_test,   label="Predicted Price (Test)")   # out-of-sample
plt.axvline(data.index[split_index], color="red", linestyle="--",
            label=f"Train/Test Split ({data.index[split_index].date()})")
plt.title(f"{ticker} Actual vs Reconstructed Predicted Price (Full Period)")
plt.xlabel("Date"); plt.ylabel("Price (USD)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("plot11_predicted_price.png", dpi=150); plt.show()


def full_metrics(y_true, y_pred, label, nll_params=None, X_in=None):
    """bundles all metrics into a dict — just to keep the results table tidy"""
    mae  = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    da   = np.mean(np.sign(y_true) == np.sign(y_pred))
    row  = {"Model": label, "MAE": mae, "RMSE": rmse, "Directional Accuracy": da}
    if nll_params is not None and X_in is not None:
        row["Avg NLL"] = negative_log_likelihood(nll_params, X_in, y_true) / len(y_true)
    return row

nll_params = np.concatenate([beta_hat, [np.log(sigma_hat)]])

results_df = pd.DataFrame([
    full_metrics(y_test, y_pred_test, "MLE Linear Regression", nll_params, X_test),
    full_metrics(y_test, y_zero,      "Baseline: Zero"),
    full_metrics(y_test, y_mean_bl,   "Baseline: Mean"),
    full_metrics(y_test, y_prev,      "Baseline: Previous Return"),
]).set_index("Model").round(6)

print("\n    RESULTS SUMMARY")
print(results_df.to_string())
