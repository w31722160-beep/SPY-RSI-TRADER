# SPY-RSI-TRADER

by William Lovequist

An RSI strategy on SPY, backtested against just buying and holding it.

Every January it tests about 1,400 RSI rules on the previous 8 years, keeps the best 25, and averages them for the coming year. On top of that:

- hold at least 60% while SPY is above its 200 day average
- cut the position when volatility gets high
- 1.5x leverage, with borrowing costs included

## Results

Out of sample, 2002 to December 2026. Costs, interest on cash and next-day fills are included.

|                 | Strategy | Buy and hold |
|-----------------|---------:|-------------:|
| Return per year |     9.4% |         9.7% |
| Worst drawdown  |     -28% |         -55% |
| Sharpe          |     0.59 |         0.49 |

So it did **not** beat buy and hold on return. What it did was get close with much smaller drawdowns.

Split by period:

|                  | Strategy | Buy and hold |
|------------------|---------:|-------------:|
| 2002-2019, /year |     9.0% |         8.0% |
| 2020-2026, /year |    10.2% |        14.2% |

## Things to know before trusting it

- It has lagged since 2020, and in 2022 it lost 25% while SPY lost 18%.
- RSI helps a bit (before 2020: 9.0% a year vs 7.3% for the same sizing without it, at equal average exposure), but that is not proof of a lasting edge.
- I changed the design several times after seeing results, including results after 2019, so none of this is a perfectly clean test. The rules are now frozen as of 2026-12-23 and the script tracks performance after that date separately.
- Leverage makes losses bigger too. Set `LEVERAGE = 1.0` to turn it off.

## Running it

Paste `spy_rsi.py` into a Google Colab cell and run it, or locally:

```
pip install -r requirements.txt
python spy_rsi.py
```

It downloads data from Yahoo Finance, draws the charts, prints today's target position and writes `results.txt`. Run it after 4pm ET, otherwise today's price is not final.

This is a research project, not financial advice. It does not place trades.
