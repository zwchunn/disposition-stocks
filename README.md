# Trading restrictions and entry timing in Taiwan

**When should a long position be opened during a trading restriction?** The study covers eight electronics industries and does not filter on the sign of the prior return.

![Old regime cumulative simple return](performance.svg)

## Research design

- Each year, use completed events from the preceding three calendar years. Normalize the first ten closes to the pre-event close. Select the earliest minimum of the cross-sectional median path on days 2 through 9.
- Merge adjacent or overlapping restrictions on the same security. Buy at the selected close and exit at the first tradable open after release. Mark open lots to market at the end of each sample.
- The revised regime starts August 10, 2026. Test days 3 and 5 separately. These are short-sample comparisons.
- Allocate TWD 100,000 per fill without a total capital cap. Compare against a shadow account with TWD 5 million and six slots, prioritizing lagged liquidity. Excluded-trade statistics use equal tickets.

## Historical simulation

| Sample | Buys | Peak ticket cost | Simple return | Sharpe | Drawdown (pp) |
|---|---:|---:|---:|---:|---:|
| 2019-01-02 to 2026-08-07, rolling | 1,492 | 6.1m | 125.52% | 1.91 | -11.85 |
| Aug 10 to Dec 11, 2026, day 3 | 166 | 1.8m | 11.02% | 1.19 | -19.19 |
| Same dates, day 5 | 153 | 1.1m | 9.72% | 1.28 | -15.57 |

Returns divide net P&L by the ex-post peak cost of concurrent positions. This is not a fixed-account yield. In the day-three comparison, the 60 additional closed trades averaged 3.21% net. Historical classifications after Nov 9, 2026 use the latest available snapshot.

## Private input contract

- `notices.csv` contains stock_id, announcement_date, disposal_start and disposal_end. Supply eligible electronics notices with transition corrections applied.
- `market.npz` contains cal, ids, closing_price, entry_price (adjusted open), can_mark, can_buy_close, can_sell_open, delist, liquidity and training. The training matrix holds integer triples (stock column, start row, inclusive end row) from eligible non-overlapping training notices. Execution uses the separate merged notices.
- Restriction flags and prices come from historical exchange notices and prepared daily data. Auction fills, settlement and collateral availability are not verified.

## Run locally

Python 3.12 with NumPy and pandas. From this directory:

```bash
python -m pip install -r requirements.txt
python backtest.py
python -m unittest -v
python backtest.py --data /path/to/prepared_inputs
```

The first run generates a small synthetic fixture offline. Only the last command needs local historical inputs. The repository includes aggregate historical results, not licensed TEJ observations. See `demo.py` for concrete array shapes and column names. Calendar dates are sorted trading days, price matrices are session by security, ids and delisting dates are per security, and missing delisting dates use NumPy NaT.

Full costs are 0.057% commission and 0.05% slippage per side, plus 0.30% sell tax. Daily data cannot establish actual auction fills. All displayed results are research simulations. Sharpe uses daily observations, a zero risk-free rate and 252 sessions per year. Simple drawdown is the fall from the running high in percentage points.
