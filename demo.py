"""Create artificial calendars, prices and notices for a small offline example."""
import numpy as np
import pandas as pd


def example(folder):
    dates = pd.bdate_range("2016-01-01", "2026-09-30")
    ids = [f"SIM{i}" for i in range(8)]
    shape = (len(dates), len(ids))
    price = np.full(shape, 100.0)
    training, notices = [], []
    for year in range(2016, 2027):
        start = dates.searchsorted(f"{year}-04-06")
        for j, name in enumerate(ids):
            price[start:start+4, j] = [98, 96, 94, 97]
            training.append((j, start, start + 9))
            notices.append((name, dates[start-1], dates[start], dates[start+9]))
    start = dates.searchsorted("2026-08-17")
    for j, name in enumerate(ids):
        notices.append((name, dates[start-1], dates[start], dates[start+4]))
        price[start+2, j] = 95
    ok = np.ones(shape, dtype=bool)
    np.savez(folder / "market.npz", cal=dates.values, ids=ids, training=training,
             closing_price=price, entry_price=price + 1, can_mark=ok, can_buy_close=ok,
             can_sell_open=ok, liquidity=price, delist=np.full(len(ids), np.datetime64("NaT", "ns")))
    pd.DataFrame(notices, columns=["stock_id", "announcement_date", "disposal_start",
                                  "disposal_end"]).to_csv(folder / "notices.csv", index=False)

