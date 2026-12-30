"""CPU-only checks of catalog masks, aggregation, model routing and saved results."""
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import full_ranking as full


def example():
    # User 1 repeats target 28, user 2 has more than K targets, user 3 has no dev row.
    dev = pd.DataFrame(dict(user_id=[1, 2], item_id=[29, 3]))
    test = pd.DataFrame(dict(user_id=[3, 1, 1, 1] + [2] * 21,
                             item_id=[2, 28, 18, 28] + list(range(4, 25))))
    return SimpleNamespace(n_users=4, n_items=31, train_clicked_set={1: {30}, 2: {1, 2}, 3: {1}},
                           data_df={"train": pd.DataFrame(dict(user_id=[1, 2, 2, 3], item_id=[30, 1, 2, 1])),
                                    "dev": dev, "test": test})


class FullRankingTests(unittest.TestCase):
    def test_masks_macro_and_topk(self):
        sets = full.user_sets(example())
        users = torch.tensor([[0.], [1.], [-1.], [0.]])
        items = torch.arange(31).view(-1, 1)
        arrays = full.rank_all(users, items, *sets, batch_size=2)
        single = full.rank_all(users, items, *sets, batch_size=1)
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], single[key])
        np.testing.assert_array_equal(arrays["user"], [1, 2, 3])
        np.testing.assert_array_equal(arrays["n_pos"], [2, 21, 1])
        np.testing.assert_array_equal(arrays["n_candidates"], [28, 27, 29])
        np.testing.assert_array_equal(arrays["top20"][0], np.arange(28, 8, -1))
        np.testing.assert_array_equal(arrays["top20"][1], np.arange(4, 24))
        # An exact tie resolves by ascending item ID, never padding or seen items.
        np.testing.assert_array_equal(arrays["top20"][2], np.arange(2, 22))
        np.testing.assert_allclose(arrays["Recall@10"], [0.5, 10/21, 1])
        np.testing.assert_allclose(arrays["Recall@20"], [1, 20/21, 1])
        ideal = 1 + 1 / math.log2(3)
        np.testing.assert_allclose(arrays["NDCG@10"], [1/ideal, 1, 1])
        np.testing.assert_allclose(arrays["NDCG@20"], [(1 + 1 / math.log2(12))/ideal, 1, 1])

    def test_conflicting_target_is_an_error(self):
        corpus = example()
        corpus.train_clicked_set[1].add(28)
        with self.assertRaisesRegex(ValueError, "excluded item"):
            full.user_sets(corpus)

    def test_extra_student_and_preservation(self):
        corpus = example()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "experiments"
            folder = exp / "ideas" / "example" / "2025"
            folder.mkdir(parents=True)
            args = full.config("SimRec", "example", folder, "cpu", 2025)
            args.train = 0
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(20)
                student = full.SimRec(args, corpus)
            torch.save(student.state_dict(), folder / "New.pt")
            self.assertEqual(full.checkpoint(exp, "example", 2025, "SimRec"), folder / "SimRec.pt")
            main = exp / "main" / "example" / "2025"
            main.mkdir(parents=True)
            (main / "SimRec.pt").touch()
            self.assertEqual(full.checkpoint(exp, "example", 2025, "SimRec"), main / "SimRec.pt")
            inputs = (corpus, full.user_sets(corpus), "example", 2025, "New", {}, 2)
            with patch.object(full, "ROOT", root), patch.object(full, "EXPERIMENTS", exp):
                full.evaluate(*inputs)
                out = exp / "full" / "example" / "2025"
                summary = json.loads((out / "New.json").read_text())
                with np.load(out / "New.npz") as saved:
                    for key in full.METRICS:
                        self.assertAlmostEqual(summary["test"][key], saved[key].mean())
                before = (out / "New.json").stat().st_mtime_ns
                full.evaluate(*inputs)
                self.assertEqual(before, (out / "New.json").stat().st_mtime_ns)
                with self.assertRaises(FileExistsError):
                    full.evaluate(*inputs[:-2], {"train": "changed"}, 2)


if __name__ == "__main__":
    unittest.main()
