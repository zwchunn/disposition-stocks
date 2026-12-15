"""Walk-forward entry dates for Taiwan stocks under trading restrictions."""
from collections import defaultdict
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

BUY, SELL = 0.00107, 0.00407

CHANGE = pd.Timestamp("2026-08-10")
LOT = 100_000


def select_day(m, dates, year):
    paths = []
    for j, start, end in m["training"]:
        if start < 1 or end >= len(dates) or end - start < 9:
            continue
        if dates[start].year < year - 3 or dates[end].year >= year:
            continue
        window = slice(start - 1, start + 10)
        if m["can_mark"][window, j].all():
            prices = m["closing_price"][window, j]
            paths.append(prices / prices[0] - 1)
    if not paths:
        raise ValueError(f"No complete training paths for {year}")
    # Path zero is the prior close. Only days 2 through 9 are candidates.
    return int(2 + np.argmin(np.median(paths, axis=0)[2:10]))


def episodes(notices, dates, ids):
    lookup = {code: j for j, code in enumerate(ids)}
    valid = notices.disposal_start > notices.announcement_date
    for code, group in notices[valid].groupby("stock_id"):
        if code not in lookup:
            continue
        merged = []
        for row in group.sort_values("disposal_start").itertuples():
            start = dates.searchsorted(row.disposal_start)
            end = dates.searchsorted(row.disposal_end, side="right") - 1
            if start > end:
                continue
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        for start, end in merged:
            yield lookup[code], start, end


def simulate(m, dates, spells, first, stop, rule):
    orders = defaultdict(list)
    blocked = np.zeros_like(m["can_mark"])
    for j, start, end in spells:
        blocked[start:end + 1, j] = True
        if first <= start < stop:
            t = start + rule[dates[start].year] - 1
            if t <= end and t < stop and m["can_buy_close"][t, j]:
                orders[t].append((j, end))

    # Each accepted order uses an equal ticket. Track a six-slot shadow book
    # to identify the additional trades enabled by removing the capital cap.
    limited_cash = 5_000_000.0
    book, completed, missed, equity, counts = [], [], [], [], []
    for t in range(first, stop):
        remaining = []
        for j, end, basis, mark, allocated in book:
            sell = t > end and not blocked[t, j] and m["can_sell_open"][t, j]
            dead = m["cal"][t] >= m["delist"][j] and not m["can_mark"][t, j]
            if sell or dead:
                gross = m["entry_price"][t, j] * (1 - SELL) / basis if sell else 0
                limited_cash += allocated * gross
                completed.append(gross - 1)
                if not allocated:
                    missed.append(gross - 1)
            else:
                if m["can_mark"][t, j]:
                    mark = m["closing_price"][t, j]
                remaining.append((j, end, basis, mark, allocated))
        book = remaining
        held = {lot[0] for lot in book if lot[-1]}

        def priority(order):
            j = order[0]
            liquidity = m["liquidity"][t, j]
            return (-liquidity if np.isfinite(liquidity) else np.inf, m["ids"][j])

        for j, end in sorted(orders[t], key=priority):
            amount = 0
            if len(held) < 6 and limited_cash > 0.01 and j not in held:
                amount = min(limited_cash, 5_000_000 / 6)
                limited_cash -= amount
                held.add(j)
            price = m["closing_price"][t, j]
            book.append((j, end, price * (1 + BUY), price, amount))
        unrealized = sum(mark / basis - 1 for _, _, basis, mark, _ in book)
        equity.append(sum(completed) + unrealized)
        counts.append(len(book))

    peak = max(counts, default=0)
    if not peak:
        raise ValueError("No fills during this period.")
    curve = np.r_[0.0, equity] / peak
    daily = np.diff(curve)
    return dict(entries=len(completed) + len(book), closed=len(completed),
                peak_cost=peak * LOT, simple_return=curve[-1],
                drawdown=(curve - np.maximum.accumulate(curve)).min(),
                sharpe=daily.mean() / daily.std(ddof=1) * np.sqrt(252),
                excluded_closed=len(missed), excluded_mean=np.mean(missed) if missed else np.nan)


def run(folder):
    with np.load(folder / "market.npz", allow_pickle=False) as data:
        m = dict(data)
    dates = pd.DatetimeIndex(m["cal"])
    notices = pd.read_csv(folder / "notices.csv", dtype={"stock_id": str},
                          parse_dates=["announcement_date", "disposal_start", "disposal_end"])
    spells = list(episodes(notices, dates, m["ids"]))
    first, split = dates.searchsorted([pd.Timestamp("2019-01-01"), CHANGE])
    annual = {y: select_day(m, dates, y) for y in sorted(set(dates[first:split].year))}
    print("Entry days by year:", annual)
    rows = [dict(rule="pre_rolling", **simulate(m, dates, spells, first, split, annual))]
    for day in (3, 5):
        rules = dict.fromkeys(dates[split:].year, day)
        if split < len(dates):
            result = simulate(m, dates, spells, split, len(dates), rules)
            rows.append(dict(rule=f"post_day_{day}", **result))
    return pd.DataFrame(rows)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory with prepared research inputs")
    folder = parser.parse_args().data
    if folder is None:
        from demo import example
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            print("Synthetic demo. These are not historical results.")
            example(Path(tmp))
            result = run(Path(tmp))
    else:
        result = run(folder)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

