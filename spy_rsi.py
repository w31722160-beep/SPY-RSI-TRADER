"""
SPY RSI strategy vs. buy and hold.
by William Lovequist

Runs as a single Colab cell or with `python spy_rsi.py`.
Backtest only. It prints a target position but does not place orders.
"""
import sys, subprocess, itertools, json

try:
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "yfinance"])
    import yfinance as yf

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# settings
TICKER = "SPY"
START = "1993-01-01"
END = None                       # None = up to today
TRAIN_YEARS = 8                  # history used to pick rules each year
TOP_K = 25                       # average the best 25 rule sets, one alone is too jumpy
COST_BPS = 2.0                   # per unit traded
EXEC_LAG = 1                     # 1 = fill at the next day's close
VALIDATION_START = "2020-01-01"
CORE_EXPOSURE = 0.60             # minimum position while above the 200 day average
VOL_CAP = 0.20                   # shrink the position when 20 day vol is higher than this
LEVERAGE = 1.5                   # 1.0 = no borrowing
BORROW_SPREAD = 0.015            # paid on top of the T-bill rate
FROZEN_ON = "2026-12-23"         # results after this date are the real test, leave it alone

# rule grid
PERIODS   = [2, 3, 5, 7, 10, 14, 21]
DIP_BUY   = [10, 15, 20, 25, 30, 35, 40]     # dip mode: buy when RSI < this
DIP_SELL  = [50, 55, 60, 65, 70, 75, 80]     # dip mode: sell when RSI > this
MOM_LEVEL = [35, 40, 45, 50, 55]             # momentum mode: long while RSI > this
TREND     = [0, 200]                         # 0 = none, 200 = dip buys only above 200d SMA
IDLE      = [0.0, 0.5]                       # exposure held when there is no signal

C_STRAT, C_BH, C_GOOD, C_BAD = "#2563eb", "#6b7280", "#16a34a", "#dc2626"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

# data
def download(ticker):
    df = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

raw = download(TICKER)
if raw.empty:
    raise RuntimeError("No price data returned. Wait a minute and run the cell again.")
price = raw["Close"].dropna().astype(float)
idx = price.index
ret = price.pct_change().fillna(0.0)

try:
    irx = download("^IRX")["Close"].reindex(idx).ffill()
    if irx.notna().mean() < 0.5:
        raise ValueError
    cash = (irx.fillna(0.0) / 100 / 252).shift(1).fillna(0.0)   # T-bill yield on idle money
    CASH_NOTE = "13-week T-bill (^IRX)"
except Exception:
    cash = pd.Series(0.0, index=idx)
    CASH_NOTE = "0% (T-bill download failed)"

# RSI
def rsi(series, n):
    d = series.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    total = up + dn
    return (100 * up / total.where(total > 0)).fillna(50.0)

RSI = {n: rsi(price, n) for n in PERIODS}
above200 = (price > price.rolling(200).mean()).values

# build every rule set
def ffill_state(entry, exit_):
    """1 after a buy, 0 after a sell, otherwise hold what we had."""
    s = np.where(entry, 1.0, np.where(exit_, 0.0, np.nan))
    return pd.Series(s).ffill().fillna(0.0).values

params, columns = [], []
for n, lo, hi, tr, idle in itertools.product(PERIODS, DIP_BUY, DIP_SELL, TREND, IDLE):
    r = RSI[n].values
    entry = (r < lo) & (above200 if tr else True)
    state = ffill_state(entry, r > hi)
    params.append(dict(mode="dip", n=n, buy=lo, sell=hi, trend=tr, idle=idle))
    columns.append(idle + (1 - idle) * state)
for n, level, idle in itertools.product(PERIODS, MOM_LEVEL, IDLE):
    state = (RSI[n].values > level).astype(float)
    params.append(dict(mode="mom", n=n, buy=level, sell=level, trend=0, idle=idle))
    columns.append(idle + (1 - idle) * state)
SIG = np.column_stack(columns).astype(np.float32)     # target exposure decided at each close
del columns

def shift_rows(a, k):
    out = np.zeros_like(a)
    out[k:] = a[:-k]
    return out

def backtest(target, lag=EXEC_LAG, cost_bps=COST_BPS):
    """target: exposure decided at each close. Returns (daily returns, held exposure)."""
    held = target.shift(1 + lag).fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    interest = (held - 1).clip(lower=0) * BORROW_SPREAD / 252    # T-bill part is in the cash term
    return held * ret + (1 - held) * cash - interest - turnover * cost_bps / 1e4, held

# Daily returns of every parameter set (used only to RANK sets on past data)
held_all = shift_rows(SIG, 1 + EXEC_LAG)
turn_all = np.abs(np.diff(held_all, axis=0, prepend=0))
r32, c32 = ret.values.astype(np.float32)[:, None], cash.values.astype(np.float32)[:, None]
GRID_RET = held_all * r32 + (1 - held_all) * c32 - turn_all * np.float32(COST_BPS / 1e4)
del turn_all

def score(block, cash_block):
    """Annualised excess Sharpe for each column."""
    ex = block - cash_block
    sd = ex.std(axis=0)
    return np.where(sd > 1e-9, ex.mean(axis=0) / np.maximum(sd, 1e-9) * np.sqrt(252), -9.0)

# walk-forward: only past years pick the rules
years = sorted(set(idx.year))
first_test = years[0] + TRAIN_YEARS + 1
if first_test > years[-1]:
    raise RuntimeError("Not enough history for TRAIN_YEARS.")

def walk_forward(train_years):
    """Each year: pick the best rule sets on the previous `train_years`, trade them that year."""
    out = pd.Series(np.nan, index=idx)
    rows = []
    for year in range(first_test, years[-1] + 1):
        tr_mask = (idx.year >= year - train_years) & (idx.year < year)
        te_mask = idx.year == year
        tr_pos = np.where(tr_mask)[0][:-(1 + EXEC_LAG)]       # small gap: no leakage
        s = score(GRID_RET[tr_pos], c32[tr_pos])
        best = np.argsort(s)[::-1][:TOP_K]
        out.iloc[np.where(te_mask)[0]] = SIG[te_mask][:, best].mean(axis=1)
        bp = [params[i] for i in best]
        rows.append(dict(year=year,
                         med_period=np.median([p["n"] for p in bp]),
                         med_buy=np.median([p["buy"] for p in bp]),
                         med_sell=np.median([p["sell"] for p in bp]),
                         pct_momentum=np.mean([p["mode"] == "mom" for p in bp]),
                         pct_trend=np.mean([p["trend"] > 0 for p in bp]),
                         avg_idle=np.mean([p["idle"] for p in bp]),
                         train_sharpe=float(s[best].mean())))
    return out.fillna(0.0), pd.DataFrame(rows).set_index("year")

model_target, chosen = walk_forward(TRAIN_YEARS)

def year_sharpe(t, y):
    held_ = t.shift(1 + EXEC_LAG).fillna(0.0)
    r = (held_ * ret + (1 - held_) * cash)[idx.year == y]
    return float(score(r.values[:, None], cash[idx.year == y].values[:, None])[0])

chosen["test_sharpe"] = [year_sharpe(model_target, y) for y in chosen.index]

# position sizing
rsi_target = model_target                             # pure walk-forward RSI model
vol20 = ret.rolling(20).std() * np.sqrt(252)          # uses only data up to each close

def overlay(t, core=0.0, vol_cap=None):
    out = t.copy()
    if core:
        out = out.where(~(above200 & (out < core)), core)
    if vol_cap:
        scale = (vol_cap / vol20).clip(upper=1.0).fillna(1.0)
        out = out * ((scale * 10).round() / 10)        # 10% steps, to limit churn
    return out

target = overlay(rsi_target, CORE_EXPOSURE, VOL_CAP) * LEVERAGE

# results
oos_start = idx[idx.year >= first_test][0]
strat_full, held_full = backtest(target)
strat, bh = strat_full[oos_start:], ret[oos_start:]
held, cash_o = held_full[oos_start:], cash[oos_start:]

def equity(r):   return (1 + r).cumprod()
def drawdown(r):
    e = equity(r)
    return e / np.maximum(e.cummax(), 1.0) - 1
def cagr(r):     return equity(r).iloc[-1] ** (252 / len(r)) - 1

def metrics(r, c=None):
    c = cash.reindex(r.index) if c is None else c
    ex = r - c
    downside = np.sqrt((ex.clip(upper=0) ** 2).mean())
    mdd = drawdown(r).min()
    return {"Total return %": (equity(r).iloc[-1] - 1) * 100,
            "CAGR %": cagr(r) * 100,
            "Volatility %": r.std() * np.sqrt(252) * 100,
            "Sharpe": ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else 0,
            "Sortino": ex.mean() / downside * np.sqrt(252) if downside > 0 else 0,
            "Max drawdown %": mdd * 100,
            "Calmar": cagr(r) / abs(mdd) if mdd < 0 else 0,
            "Worst day %": r.min() * 100}

def table(mask_start, mask_end):
    s, b = strat[mask_start:mask_end], bh[mask_start:mask_end]
    if len(s) < 60:
        return None
    return pd.DataFrame({"RSI strategy": metrics(s), "Buy & Hold": metrics(b)}).round(2)

val_start = pd.Timestamp(VALIDATION_START)
tables = {"FULL out-of-sample": table(oos_start, idx[-1]),
          f"DEVELOPMENT (before {VALIDATION_START})": table(oos_start, val_start - pd.Timedelta(days=1)),
          f"VALIDATION (from {VALIDATION_START})": table(val_start, idx[-1])}

# Trades = episodes where exposure is clearly above its "idle" level
in_pos = rsi_target.shift(1 + EXEC_LAG).fillna(0.0)[oos_start:] > 0.6   # RSI signal episodes
starts = np.where(in_pos & ~in_pos.shift(1, fill_value=False))[0]
ends = np.where(~in_pos & in_pos.shift(1, fill_value=False))[0]
trades = []
for a in starts:
    later = ends[ends > a]
    b = later[0] if len(later) else len(in_pos)
    trades.append((b - a, (1 + strat.iloc[a:b]).prod() - 1))
tdf = pd.DataFrame(trades, columns=["days", "ret"])
trade_stats = {"episodes": len(tdf),
               "win rate %": round((tdf.ret > 0).mean() * 100, 1) if len(tdf) else 0,
               "avg return %": round(tdf.ret.mean() * 100, 2) if len(tdf) else 0,
               "avg days": round(tdf.days.mean(), 1) if len(tdf) else 0,
               "avg exposure %": round(held.mean() * 100, 1),
               "yearly turnover (x)": round(held.diff().abs().sum() / (len(held) / 252), 1)}

beta = np.cov(strat - cash_o, bh - cash_o)[0, 1] / np.var(bh - cash_o, ddof=1)
alpha = ((strat - cash_o).mean() - beta * (bh - cash_o).mean()) * 252
up, down = bh > 0, bh < 0
capture = {"beta": round(beta, 2), "alpha %/yr": round(alpha * 100, 2),
           "up-day capture %": round(strat[up].mean() / bh[up].mean() * 100, 1),
           "down-day capture %": round(strat[down].mean() / bh[down].mean() * 100, 1)}

# Does the model beat simply holding LESS SPY? (same average exposure, rest in cash)
w = held.mean()
same_exp = w * bh + (1 - w) * cash_o - max(w - 1, 0) * BORROW_SPREAD / 252

annual = pd.DataFrame({"strategy": (1 + strat).groupby(strat.index.year).prod() - 1,
                       "buy_hold": (1 + bh).groupby(bh.index.year).prod() - 1}) * 100
annual["diff"] = annual.strategy - annual.buy_hold

CRISES = {"Dot-com 2001-02": ("2001-01-01", "2002-10-09"), "GFC 2007-09": ("2007-10-09", "2009-03-09"),
          "COVID 2020": ("2020-02-19", "2020-03-23"), "Bear 2022": ("2022-01-03", "2022-10-12"),
          "Tariff shock 2025": ("2025-02-19", "2025-04-08")}
crisis_rows = {}
for name, (a, b) in CRISES.items():
    s = strat[a:b]
    if len(s) > 5 and oos_start <= pd.Timestamp(a) + pd.Timedelta(days=10):
        crisis_rows[name] = {"strategy %": (equity(s).iloc[-1] - 1) * 100,
                             "buy&hold %": (equity(bh[a:b]).iloc[-1] - 1) * 100}
crisis = pd.DataFrame(crisis_rows).T.round(1)

# is RSI actually helping? compare against the same sizing without it (pre-2020 only)
def build(model, lev):
    return overlay(model, CORE_EXPOSURE, VOL_CAP) * lev

dev_slice = slice(oos_start, val_start - pd.Timedelta(days=1))
no_rsi = rsi_target * 0
# scale the no-RSI control so it holds as much SPY on average as the RSI version
match = build(rsi_target, LEVERAGE)[dev_slice].mean() / build(no_rsi, LEVERAGE)[dev_slice].mean()
VARIANTS = {f"RSI, {LEVERAGE}x": build(rsi_target, LEVERAGE),
            "RSI, 1x (no borrowing)": build(rsi_target, 1.0),
            f"No RSI, {LEVERAGE}x": build(no_rsi, LEVERAGE),
            "No RSI, same avg exposure": build(no_rsi, LEVERAGE * match)}

def dev_row(t):
    r, h = backtest(t)
    m = metrics(r[dev_slice])
    m["Avg exposure %"] = h[dev_slice].mean() * 100
    return m, r[oos_start:]

abl, abl_curves = {}, {}
for name, t in VARIANTS.items():
    abl[name], abl_curves[name] = dev_row(t)
bm = metrics(bh[dev_slice]); bm["Avg exposure %"] = 100.0
abl["Buy & Hold"], abl_curves["Buy & Hold"] = bm, bh
COLS = ["CAGR %", "Sharpe", "Max drawdown %", "Volatility %", "Avg exposure %"]
ablation = pd.DataFrame(abl).T[COLS].round(2)
ladder = pd.DataFrame({f"{lv}x": dev_row(build(rsi_target, lv))[0] for lv in [1.0, 1.25, 1.5, 2.0]}).T[COLS].round(2)

# Sensitivity to friction
sens = []
for lag in [0, 1, 2]:
    for cost in [0, 2, 5, 10]:
        r, _ = backtest(target, lag, cost)
        sens.append((lag, cost, cagr(r[oos_start:]) * 100))
sens = pd.DataFrame(sens, columns=["lag", "cost", "cagr"]).pivot(index="lag", columns="cost", values="cagr")

# Block bootstrap: how sure can we be about the CAGR gap?
rng = np.random.default_rng(42)
lr = np.log1p(strat).values - np.log1p(bh).values
BLOCK, SIMS = 63, 2000
n_blocks = len(lr) // BLOCK + 1
starts_bs = rng.integers(0, len(lr) - BLOCK, size=(SIMS, n_blocks))
pick = (starts_bs[:, :, None] + np.arange(BLOCK)).reshape(SIMS, -1)[:, :len(lr)]
boot = (np.exp(lr[pick].mean(axis=1) * 252) - 1) * 100
p_beat = float((boot > 0).mean())

# What does RSI actually predict? Mean forward 5-day return by RSI bucket
fwd5 = price.shift(-5) / price - 1
bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
labels = [f"{a}-{b}" for a, b in zip(bins[:-1], bins[1:])]
def bucket_table(n):
    d = pd.DataFrame({"b": pd.cut(RSI[n], bins, labels=labels, include_lowest=True),
                      "f": fwd5 * 100, "trend": np.where(above200, "above 200d", "below 200d")})
    d = d.iloc[200:][lambda x: x.index < val_start].dropna()   # development data only
    g = d.groupby(["b", "trend"], observed=False).f
    return g.mean().unstack(), g.count().unstack()
buckets = {n: bucket_table(n) for n in (2, 14)}

# charts
def show(fig, title):
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.show()

print("SPY RSI - by William Lovequist")
print(f"Out-of-sample: {oos_start.date()} to {idx[-1].date()} | cash: {CASH_NOTE}\n")
for name, t in tables.items():
    if t is not None:
        print(f"--- {name} ---\n{t.to_string()}\n")

# 1. Performance
fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.4, 1]})
ax[0].plot(10000 * equity(strat), color=C_STRAT, label="RSI strategy")
ax[0].plot(10000 * equity(bh), color=C_BH, label="Buy & Hold SPY")
ax[0].plot(10000 * equity(same_exp), color="#f59e0b", ls="--", label=f"{w:.0%} SPY + cash (same avg exposure)")
ax[0].set_yscale("log"); ax[0].set_ylabel("Value of $10,000 (log)"); ax[0].legend()
ax[1].fill_between(strat.index, drawdown(bh) * 100, 0, color=C_BH, alpha=.4, label="Buy & Hold")
ax[1].plot(drawdown(strat) * 100, color=C_STRAT, lw=1, label="RSI strategy")
ax[1].set_ylabel("Drawdown %"); ax[1].legend(loc="lower left")
ax[2].fill_between(held.index, held * 100, color=C_STRAT, alpha=.5, step="post")
ax[2].set_ylabel("Exposure %")
for a in ax:
    a.axvline(val_start, color="black", ls=":", lw=1)
show(fig, "Strategy vs. Buy & Hold (dotted line = validation starts)")

# 2. Calendar years + rolling edge
fig, ax = plt.subplots(3, 1, figsize=(13, 10))
x = np.arange(len(annual))
ax[0].bar(x - .2, annual.strategy, .4, color=C_STRAT, label="RSI")
ax[0].bar(x + .2, annual.buy_hold, .4, color=C_BH, label="Buy & Hold")
ax[0].set_xticks(x, annual.index, rotation=90); ax[0].set_title("Calendar-year return %"); ax[0].legend()
roll = lambda r: (np.exp(np.log1p(r).rolling(756).sum() / 3) - 1) * 100
gap = (roll(strat) - roll(bh)).dropna()
ax[1].fill_between(gap.index, gap, 0, where=gap >= 0, color=C_GOOD, alpha=.6)
ax[1].fill_between(gap.index, gap, 0, where=gap < 0, color=C_BAD, alpha=.6)
ax[1].set_title("Rolling 3-year CAGR edge over Buy & Hold (% points)")
rs = lambda r: (r - cash_o).rolling(252).mean() / (r - cash_o).rolling(252).std() * np.sqrt(252)
ax[2].plot(rs(strat), color=C_STRAT, label="RSI"); ax[2].plot(rs(bh), color=C_BH, label="Buy & Hold")
ax[2].set_title("Rolling 1-year Sharpe"); ax[2].legend()
show(fig, "Consistency check")

# 3. Monthly heatmaps
def heat(ax, data, title, fmt="{:.1f}", size=7):
    v = data.values.astype(float)
    lim = np.nanpercentile(np.abs(v), 95) or 1
    ax.imshow(v, cmap="RdYlGn", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(data.shape[1]), data.columns)
    ax.set_yticks(range(data.shape[0]), data.index)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=size)
    ax.set_title(title); ax.grid(False)

def monthly(r):
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    return (m * 100).unstack()

fig, ax = plt.subplots(1, 2, figsize=(15, max(5, .28 * len(annual))))
heat(ax[0], monthly(strat), "RSI strategy monthly %", size=6)
heat(ax[1], monthly(strat) - monthly(bh), "Strategy MINUS Buy & Hold", size=6)
show(fig, "Monthly returns")

# 4. Recent signals
recent = price.iloc[-378:]
fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 1.2]})
ax[0].plot(recent, color="black", lw=1.2, label="SPY (adjusted)")
ax[0].plot(price.rolling(200).mean()[recent.index], color="#f59e0b", lw=1, label="200d SMA")
chg = held_full.diff()[recent.index]
ax[0].scatter(chg[chg > .15].index, recent[chg > .15], marker="^", s=60, color=C_GOOD, label="Added exposure", zorder=3)
ax[0].scatter(chg[chg < -.15].index, recent[chg < -.15], marker="v", s=60, color=C_BAD, label="Cut exposure", zorder=3)
ax[0].legend()
ax[1].plot(RSI[2][recent.index], color="#7c3aed", lw=.9, label="RSI(2)")
ax[1].plot(RSI[14][recent.index], color=C_STRAT, lw=1.3, label="RSI(14)")
for level in (30, 70):
    ax[1].axhline(level, color=C_BH, ls="--", lw=.8)
ax[1].legend(loc="upper left", ncol=2)
ax[2].fill_between(recent.index, target[recent.index] * 100, color=C_STRAT, alpha=.5, step="post")
ax[2].set_ylabel("Model target %"); ax[2].set_ylim(0, LEVERAGE * 100 + 5)
show(fig, "Last 18 months: what the model did")

# 5. RSI predictive power
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a, n in zip(ax, (2, 14)):
    means, counts = buckets[n]
    means.where(counts >= 20).plot.bar(ax=a, color=["#2563eb", "#f97316"])
    a.axhline(fwd5[idx < val_start].mean() * 100, color="black", ls="--", lw=1)
    a.set_title(f"RSI({n}): average NEXT 5-day return %"); a.set_xlabel("RSI bucket today")
show(fig, "Does RSI predict anything? (development data; dashed = any day; buckets < 20 days hidden)")

# 6. Parameter landscape
dev_pos = np.where((idx >= oos_start) & (idx < val_start))[0]
if len(dev_pos) < 250:
    dev_pos = np.where(idx >= oos_start)[0]
gs = score(GRID_RET[dev_pos], c32[dev_pos])
gs = np.where(gs <= -9, np.nan, gs)                 # hide rule sets that never traded
pf = pd.DataFrame(params); pf["sharpe"] = gs
dip = pf[pf["mode"] == "dip"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for a, (rows, cols, title) in zip(ax[:2], [("buy", "sell", "Buy level x Sell level"),
                                          ("n", "buy", "RSI period x Buy level")]):
    pv = dip.pivot_table(index=rows, columns=cols, values="sharpe", aggfunc="mean")
    a.imshow(pv.values, cmap="viridis", aspect="auto")
    a.set_xticks(range(len(pv.columns)), pv.columns); a.set_yticks(range(len(pv.index)), pv.index)
    a.set_xlabel(cols); a.set_ylabel(rows); a.set_title(title + " (avg Sharpe)"); a.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            a.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=7)
bh_sharpe = score(ret.values[dev_pos, None], cash.values[dev_pos, None])[0]
ax[2].hist(gs[np.isfinite(gs)], bins=50, color=C_STRAT, alpha=.7)
ax[2].axvline(bh_sharpe, color="black", lw=2, label="Buy & Hold")
ax[2].set_title(f"Sharpe of all {len(params):,} rule sets"); ax[2].legend()
show(fig, "Parameter landscape (broad bright areas are trustworthy; lone spikes are luck)")

# 7. Model drift + overfitting
fig, ax = plt.subplots(2, 2, figsize=(14, 7))
ax[0, 0].plot(chosen.med_period, marker="o"); ax[0, 0].set_title("Median RSI period chosen")
ax[0, 1].plot(chosen.med_buy, marker="o", color=C_GOOD, label="buy")
ax[0, 1].plot(chosen.med_sell, marker="o", color=C_BAD, label="sell")
ax[0, 1].set_title("Median buy / sell level"); ax[0, 1].legend()
ax[1, 0].plot(chosen.pct_momentum * 100, marker="o", label="% momentum rules")
ax[1, 0].plot(chosen.pct_trend * 100, marker="o", label="% using 200d filter")
ax[1, 0].set_title("Type of rules chosen"); ax[1, 0].legend()
ax[1, 1].plot(chosen.train_sharpe, marker="o", color=C_BH, label="in training")
ax[1, 1].plot(chosen.test_sharpe, marker="o", color=C_STRAT, label="next year (unseen)")
ax[1, 1].set_title("Overfitting gap: Sharpe promised vs. delivered"); ax[1, 1].legend()
show(fig, "How the model changed over time")

# 8. Luck, friction, risk
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
ax[0, 0].hist(boot, bins=60, color=C_STRAT, alpha=.7); ax[0, 0].axvline(0, color="black", lw=2)
ax[0, 0].set_title(f"Bootstrap CAGR edge %/yr (beats B&H in {p_beat:.0%} of resamples)")
heat(ax[0, 1], sens.rename(index=lambda v: f"lag {v}", columns=lambda v: f"{v} bps"),
     "CAGR % by fill delay and cost", size=9)
ax[1, 0].hist(bh * 100, bins=100, color=C_BH, alpha=.6, label="Buy & Hold", log=True)
ax[1, 0].hist(strat * 100, bins=100, color=C_STRAT, alpha=.6, label="RSI", log=True)
ax[1, 0].set_title("Daily return distribution % (log count)"); ax[1, 0].legend()
if len(crisis):
    crisis.plot.barh(ax=ax[1, 1], color=[C_STRAT, C_BH])
    ax[1, 1].invert_yaxis()
ax[1, 1].set_title("Return during market crashes %")
show(fig, "Luck, friction and crash behaviour")

# 9. with and without RSI
fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
for name, r in abl_curves.items():
    ax[0].plot(equity(r), label=name, lw=1.6 if name.startswith("RSI, 1.5") else 1)
ax[0].set_yscale("log"); ax[0].legend(); ax[0].axvline(val_start, color="black", ls=":")
ax[0].set_title("Growth of $1 (log)")
for name, row in ablation.iterrows():
    ax[1].scatter(-row["Max drawdown %"], row["CAGR %"], s=60)
    ax[1].annotate(name, (-row["Max drawdown %"], row["CAGR %"]), fontsize=8)
ax[1].set_xlabel("Max drawdown % (left is better)"); ax[1].set_ylabel("CAGR % (up is better)")
ax[1].set_title("Development period only")
show(fig, "With and without RSI")
print("--- ABLATION (development period) ---")
print(ablation.to_string())
print("\n--- LEVERAGE CHOICES (development period) ---")
print(ladder.to_string())

# forward test
now_ny = pd.Timestamp.now(tz="America/New_York")
fwd_s = strat[strat.index > pd.Timestamp(FROZEN_ON)]
if len(fwd_s) and fwd_s.index[-1].date() == now_ny.date() and now_ny.hour < 16:
    fwd_s = fwd_s.iloc[:-1]                             # ignore today's unfinished bar
fwd_b = bh.reindex(fwd_s.index)
forward = {"frozen on": FROZEN_ON, "trading days since": int(len(fwd_s))}
if len(fwd_s):
    forward["strategy %"] = round(float(equity(fwd_s).iloc[-1] - 1) * 100, 2)
    forward["buy&hold %"] = round(float(equity(fwd_b).iloc[-1] - 1) * 100, 2)
    forward["strategy max drawdown %"] = round(float(drawdown(fwd_s).min()) * 100, 2)
    forward["buy&hold max drawdown %"] = round(float(drawdown(fwd_b).min()) * 100, 2)
if len(fwd_s) >= 5:
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot((equity(fwd_s) - 1) * 100, color=C_STRAT, label="RSI strategy")
    ax.plot((equity(fwd_b) - 1) * 100, color=C_BH, label="Buy & Hold")
    ax.set_ylabel("Return %"); ax.legend()
    show(fig, f"Forward test: data the model was never tuned on (since {FROZEN_ON})")
print("\n--- FORWARD TEST ---")
for k, v in forward.items():
    print(f"{k}: {v}")

# summary and warnings
full, b_m = metrics(strat), metrics(bh)
flags = []
if full["CAGR %"] < b_m["CAGR %"]:
    flags.append(f"Trails Buy&Hold CAGR by {b_m['CAGR %'] - full['CAGR %']:.2f} pts/yr.")
if full["Sharpe"] <= b_m["Sharpe"]:
    flags.append("Sharpe is not better than Buy&Hold.")
if full["Sharpe"] <= metrics(same_exp)["Sharpe"] + 0.05:
    flags.append("Little or no better than holding less SPY with the same average exposure.")
if chosen.train_sharpe.mean() - chosen.test_sharpe.mean() > 0.3:
    flags.append("Large train-vs-next-year Sharpe gap (overfitting).")
if p_beat < 0.95:
    flags.append(f"CAGR edge not statistically convincing (beats B&H in {p_beat:.0%} of resamples).")
if 0 in sens.index and sens.loc[0].iloc[1] - sens.loc[1].iloc[1] > 1:
    flags.append("Result depends heavily on filling at the signal close.")

last = idx[-1]
signal_now = float(target.iloc[-1])
rsi_now = float(rsi_target.iloc[-1])
print("=" * 70)
print(f"MODEL SIGNAL after the {last.date()} bar: target {signal_now:.0%} SPY, "
      + (f"{1 - signal_now:.0%} cash" if signal_now <= 1 else f"{signal_now - 1:.0%} BORROWED"))
print(f"RSI(2) = {RSI[2].iloc[-1]:.1f} | RSI(14) = {RSI[14].iloc[-1]:.1f} | "
      f"{'above' if above200[-1] else 'below'} 200d SMA")
print(f"RSI model alone: {rsi_now:.0%} | 20d volatility: {vol20.iloc[-1]:.0%}")
if last.date() == now_ny.date() and now_ny.hour < 16:
    print("*** PROVISIONAL: the market is still open. Re-run after 4pm ET. ***")
print("=" * 70)

# save the main numbers to a text file
with open("results.txt", "w", encoding="utf-8") as f:
    f.write(f"SPY RSI results, data through {last.date()}\n")
    for name, t in tables.items():
        if t is not None:
            f.write(f"\n{name}\n{t.to_string()}\n")
    f.write(f"\nWith and without RSI (before 2020)\n{ablation.to_string()}\n")
    f.write(f"\nLeverage (before 2020)\n{ladder.to_string()}\n")
    f.write(f"\nCalendar years %\n{annual.round(1).to_string()}\n")
    f.write(f"\nForward test\n{json.dumps(forward, indent=1)}\n")
    f.write("\nWarnings\n" + "\n".join(flags or ["none"]) + "\n")
