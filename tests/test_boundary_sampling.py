"""CPU tests for the independent boundary sampling stream."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ReChorus' / 'src'))
from models.general.boundary_sampling import MAX_PER_USER, _sample_candidates, mine_pairs


def rng(seed=2024):
    return torch.Generator(device='cpu').manual_seed(seed)


class TestBoundarySampling(unittest.TestCase):
    def setUp(self):
        # Exactly 100 unseen items, so teacher ranks can be checked by hand.
        self.clicked = torch.zeros((6, 121), dtype=torch.bool)
        self.clicked[:, 1:21] = True
        self.u = torch.ones(6, 1, requires_grad=True)
        self.i = torch.arange(121, dtype=torch.float32).view(-1, 1)

    def mine(self, mf=None, budget=25000, seed=2024, student=None):
        return mine_pairs(-self.u if student is None else student, self.i, self.u, self.i,
                          mf, self.i if mf is not None else None, self.clicked, budget, rng(seed))

    def test_exact_ranks_and_user_cap(self):
        uid, a, b = self.mine(mf=self.u)
        self.assertEqual(uid.shape, (5 * MAX_PER_USER,))
        self.assertEqual(uid.tolist().count(0), 0)
        self.assertEqual(uid.bincount().tolist()[1:], [MAX_PER_USER] * 5)
        self.assertTrue(((a >= 111) & (a <= 115)).all())
        self.assertTrue(((b >= 106) & (b <= 110)).all())
        self.assertEqual(len(set(zip(uid.tolist(), a.tolist(), b.tolist()))), len(uid))
        for t in (uid, a, b):
            self.assertEqual(t.dtype, torch.long)
            self.assertFalse(t.requires_grad)

    def test_disagreement_agreement_and_ties(self):
        self.assertGreater(len(self.mine()[0]), 0)
        self.assertEqual(len(self.mine(mf=-self.u)[0]), 0)
        self.assertEqual(len(self.mine(mf=torch.zeros_like(self.u))[0]), 0)
        self.assertEqual(len(self.mine(student=self.u)[0]), 0)
        self.assertEqual(len(self.mine(student=torch.zeros_like(self.u))[0]), 0)
        self.i.zero_()
        self.assertEqual(len(self.mine()[0]), 0)

    def test_no_padding_or_incomplete_rows(self):
        self.clicked[1:4, 21] = True
        uid, _, _ = self.mine()
        self.assertEqual(set(uid.tolist()), {4, 5})
        self.clicked[:, 21:] = True
        self.assertEqual(len(self.mine()[0]), 0)
        self.clicked = self.clicked[:, :100]
        self.assertEqual(len(self.mine()[0]), 0)

    def test_budget_and_rng_isolation(self):
        state = torch.random.get_rng_state()
        first = self.mine(budget=4)
        self.assertEqual(len(first[0]), 4)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, self.mine(budget=4))))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(first, self.mine(budget=4, seed=1))))
        self.assertEqual(len(self.mine(budget=0)[0]), 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_large_catalog(self):
        clicked = torch.zeros(12, 3126, dtype=torch.bool)
        clicked[:, 1:150] = True
        clicked[1] = True
        uid = torch.arange(1, 12)
        ids, ok = _sample_candidates(uid, clicked, rng())
        self.assertFalse(ok[0])
        self.assertTrue(ok[1:].all())
        self.assertTrue((ids[ok] >= 150).all())
        self.assertTrue((ids[ok].sort(1).values.diff(dim=1) > 0).all())
        u, i = torch.ones(12, 1), torch.arange(3126, dtype=torch.float32)[:, None]
        q, a, b = mine_pairs(-u, i, u, i, u, i, clicked, 25000, rng())
        self.assertEqual(len(q), 10 * MAX_PER_USER)
        panel = ids[q - 1].topk(15, dim=1).values
        self.assertTrue((panel[:, 5:10] == a[:, None]).any(1).all())
        self.assertTrue((panel[:, 10:15] == b[:, None]).any(1).all())


if __name__ == '__main__':
    unittest.main()
