import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtest import BUY, SELL, run, select_day
from demo import example


class BacktestTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        example(self.folder)

    def test_cap_and_release(self):
        summary = run(self.folder).set_index("rule")
        self.assertEqual(summary.loc["post_day_3", "entries"], 8)
        self.assertEqual(summary.loc["post_day_3", "excluded_closed"], 2)
        self.assertAlmostEqual(summary.loc["post_day_3", "simple_return"],
                               101 * (1 - SELL) / (95 * (1 + BUY)) - 1)

    def test_training_ignores_future(self):
        with np.load(self.folder / "market.npz") as data:
            m = dict(data)
        dates = pd.DatetimeIndex(m["cal"])
        m["closing_price"][dates.year >= 2019] *= 3
        self.assertEqual(select_day(m, dates, 2019), 3)
