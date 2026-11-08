import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# BASE_DIR is the folder holding this script. The program looks for a folder named data next to the script.
BASE_DIR = Path(__file__).parent

# Ask the user which stocks to analyze. The user types ticker symbols with commas between them.
# The code strips extra spaces and converts to uppercase, so aapl and AAPL both work.
raw = input('Enter tickers separated by commas (example: AAPL, TSLA, INTC, MSFT): ')
tickers = [t.strip().upper() for t in raw.split(',') if t.strip()]

# Read the CSV file for each ticker from the data folder.
# A missing file, or a file without Date and Adj Close columns, prints a message and skips the ticker.
raw_data = {}
for ticker in tickers:
    path = BASE_DIR / 'data' / f'{ticker}.csv'
    if not path.exists():
        print(f'Missing file: {path}. Skipping {ticker}.')
        continue
    df = pd.read_csv(path)
    if 'Date' not in df.columns or 'Adj Close' not in df.columns:
        print(f'{ticker}.csv needs Date and Adj Close columns. Skipping {ticker}.')
        continue
    df['Date'] = pd.to_datetime(df['Date'])
    raw_data[ticker] = df.set_index('Date').sort_index()

# Stop with a clear message if no file loaded.
tickers = list(raw_data.keys())
if len(tickers) == 0:
    raise SystemExit('No usable data files found. Put TICKER.csv files in the data folder.')

# Pick one date window shared by every stock. The window starts on the latest first date
# and ends on the earliest last date, so every stock has data on every day.
start_date = max(df.index[0] for df in raw_data.values())
end_date = min(df.index[-1] for df in raw_data.values())
if (end_date - start_date).days < 500:
    raise SystemExit('The files share too little history. The moving average needs about 200 trading days.')

# Trim each stock to the shared window and add a Daily Return column.
# Daily Return is the percent change in Adj Close from one day to the next.
# The first row has no previous day, so dropna removes the first row.
data = {}
for ticker in tickers:
    df = raw_data[ticker].loc[start_date:end_date].copy()
    df['Daily Return'] = df['Adj Close'].pct_change()
    data[ticker] = df.dropna()

# Summary statistics for each stock: average daily return, daily volatility (how much the daily
# return swings), yearly volatility (daily volatility scaled by the square root of 252 trading days),
# and total return over the whole window.
for ticker in tickers:
    df = data[ticker]
    mean_return = df['Daily Return'].mean()
    daily_vol = df['Daily Return'].std()
    annual_vol = daily_vol * np.sqrt(252)
    total_return = df['Adj Close'].iloc[-1] / df['Adj Close'].iloc[0] - 1
    print(ticker, round(mean_return, 4), round(daily_vol, 4), round(annual_vol, 4), round(total_return, 4))

# Correlation: put every stock's daily returns side by side, then measure how closely each pair
# moves together. A value near 1 means the two stocks move together. A value near 0 means no link.
returns = pd.DataFrame({ticker: data[ticker]['Daily Return'] for ticker in tickers})
print(returns.corr().round(2))

# Algorithm 1, moving average crossover.
# Compute a short average and a long average of the price. Hold the stock while the short average
# sits above the long average. Hold cash otherwise. Position shifts the signal by one day, because
# you only see a crossover at the close and trade the next day. Buy Hold and Strategy show the
# growth of one dollar for each approach.
def ma_backtest(df, short=50, long=200):
    df = df.copy()
    df['MA Short'] = df['Adj Close'].rolling(short).mean()
    df['MA Long'] = df['Adj Close'].rolling(long).mean()
    df = df.dropna()
    df['Signal'] = (df['MA Short'] > df['MA Long']).astype(int)
    df['Position'] = df['Signal'].shift(1).fillna(0)
    df['Strategy Return'] = df['Position'] * df['Daily Return']
    df['Buy Hold'] = (1 + df['Daily Return']).cumprod()
    df['Strategy'] = (1 + df['Strategy Return']).cumprod()
    return df

# Algorithm 2, RSI mean reversion.
# RSI compares the size of recent gains to recent losses on a scale from 0 to 100.
# Buy when RSI drops below 30 (the stock looks oversold). Sell when RSI rises above 70
# (the stock looks overbought). Between 30 and 70, keep the last position (ffill).
# Before the first signal, hold cash.
def rsi_backtest(df, period=14, low=30, high=70):
    df = df.copy()
    change = df['Adj Close'].diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df = df.dropna()
    df['Signal'] = np.nan
    df.loc[df['RSI'] < low, 'Signal'] = 1
    df.loc[df['RSI'] > high, 'Signal'] = 0
    df['Signal'] = df['Signal'].ffill().fillna(0)
    df['Position'] = df['Signal'].shift(1).fillna(0)
    df['Strategy Return'] = df['Position'] * df['Daily Return']
    df['Buy Hold'] = (1 + df['Daily Return']).cumprod()
    df['Strategy'] = (1 + df['Strategy Return']).cumprod()
    return df

# Maximum drawdown: the largest drop from a peak to a later low.
# Growth tracks one dollar over time. Peak is the highest value reached so far.
# The drawdown is how far growth sits below the peak. The function returns the worst value.
def max_drawdown(returns):
    growth = (1 + returns).cumprod()
    peak = growth.cummax()
    drawdown = growth / peak - 1
    return drawdown.min()

# Run both algorithms on every stock and store each result by ticker name.
results = {}
rsi_results = {}
for ticker in tickers:
    results[ticker] = ma_backtest(data[ticker])
    rsi_results[ticker] = rsi_backtest(data[ticker])

# Build the results table. RSI starts earlier than the crossover, so the RSI results are cut to start
# on the crossover's first date. All three strategies then cover the same days.
# Each stock gets three rows: Buy Hold, Crossover, and RSI, with total return and max drawdown.
rows = []
for ticker in tickers:
    ma_df = results[ticker]
    rsi_df = rsi_results[ticker].loc[ma_df.index[0]:]
    buy_hold = ma_df['Daily Return']
    crossover = ma_df['Strategy Return']
    rsi = rsi_df['Strategy Return']
    rows.append({'Ticker': ticker, 'Algorithm': 'Buy Hold', 'Total Return': (1 + buy_hold).prod() - 1, 'Max Drawdown': max_drawdown(buy_hold)})
    rows.append({'Ticker': ticker, 'Algorithm': 'Crossover', 'Total Return': (1 + crossover).prod() - 1, 'Max Drawdown': max_drawdown(crossover)})
    rows.append({'Ticker': ticker, 'Algorithm': 'RSI', 'Total Return': (1 + rsi).prod() - 1, 'Max Drawdown': max_drawdown(rsi)})

# Sort the table from the highest total return to the lowest, then print the table.
table = pd.DataFrame(rows).sort_values('Total Return', ascending=False)
print(table.round(4))

# Name the best and worst cases. Buy Hold is a baseline, not an algorithm, so drop those rows first.
# The top row is the best case and the bottom row is the worst case.
algos = table[table['Algorithm'] != 'Buy Hold']
print('Best case:', algos.iloc[0]['Ticker'], algos.iloc[0]['Algorithm'])
print('Worst case:', algos.iloc[-1]['Ticker'], algos.iloc[-1]['Algorithm'])

# Name the best option for each stock. Best Return picks the highest total return of all three approaches.
# Best Algorithm skips Buy Hold and picks the better of Crossover and RSI.
# Safest picks the shallowest max drawdown, which is the value closest to zero.
# Every pick looks backward. A strong past result does not guarantee a strong future result.
print('Best option for each stock:')
for ticker in tickers:
    sub = table[table['Ticker'] == ticker]
    best = sub.sort_values('Total Return', ascending=False).iloc[0]
    best_algo = sub[sub['Algorithm'] != 'Buy Hold'].sort_values('Total Return', ascending=False).iloc[0]
    safest = sub.sort_values('Max Drawdown', ascending=False).iloc[0]
    print(f"{ticker}: best return was {best['Algorithm']} at {best['Total Return']:.4f}. Best algorithm was {best_algo['Algorithm']} at {best_algo['Total Return']:.4f}. Safest was {safest['Algorithm']} at {safest['Max Drawdown']:.4f}.")

# Chart 1: price history of every stock. A log scale makes equal percent moves look equal,
# so a cheap stock and an expensive stock sit on the same footing.
plt.figure()
for ticker in tickers:
    plt.plot(data[ticker].index, data[ticker]['Adj Close'], label=ticker)
plt.legend()
plt.yscale('log')
plt.title('Adjusted close')
plt.show()

# Chart 2: growth of $1 for every ticker, one small chart per stock in a single window.
# Each chart shows Buy Hold, Crossover, and RSI on the same dates.
import math
cols = 2
n = len(tickers)
fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(12, 4 * math.ceil(n / cols)), squeeze=False)
for ax, ticker in zip(axes.flat, tickers):
    ma_df = results[ticker]
    rsi_df = rsi_results[ticker].loc[ma_df.index[0]:]
    ax.plot(ma_df.index, ma_df['Buy Hold'], label='Buy Hold')
    ax.plot(ma_df.index, ma_df['Strategy'], label='Crossover')
    ax.plot(rsi_df.index, (1 + rsi_df['Strategy Return']).cumprod(), label='RSI')
    ax.set_title(f'{ticker} growth of $1')
    ax.legend()
for ax in axes.flat[n:]:
    ax.axis('off')
plt.tight_layout()
plt.show()

# Chart 3: total return for each stock, with one bar per approach.
# The pivot reshapes the table so each stock has one row and each approach has one column.
pivot = table.pivot(index='Ticker', columns='Algorithm', values='Total Return')
pivot.plot(kind='bar')
plt.title('Total return by ticker and algorithm')
plt.ylabel('Total return (1.0 = 100%)')
plt.xticks(rotation=0)
plt.show()

# Chart 4: the same bars on a log scale. A log scale makes the short bars readable
# when one stock has a very large return. Compare bars inside each group only.
pivot.plot(kind='bar')
plt.title('Total return by ticker and algorithm (log scale)')
plt.ylabel('Total return (1.0 = 100%)')
plt.yscale('log')
plt.xticks(rotation=0)
plt.show()