"""CPU-only SimRec checks. No optimizer or training loop is involved."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ReChorus' / 'src'))
from models.general.SimRec import SimRec


class StudentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'teacher.pt'
        self.corpus = SimpleNamespace(
            n_users=5, n_items=7,
            data_df={'train': pd.DataFrame({'user_id': [1, 1, 4], 'item_id': [2, 5, 2],
                                             'neg_items': [[6], [3], [1]]})})
        torch.save({k: torch.randn(n, 3) for k, n in
                    [('users', 5), ('items', 7), ('high_users', 5), ('high_items', 7)]},
                   self.path)
        parser = SimRec.parse_model_args(argparse.ArgumentParser())
        self.args = parser.parse_args(['--emb_size', '3', '--teacher_path', str(self.path),
                                       '--top_range', '9'])
        self.args.train, self.args.device = 1, torch.device('cpu')
        self.model = SimRec(self.args, self.corpus)
        data = self.model.Dataset(self.model, self.corpus, 'train')
        self.batch = data.collate_batch([data[i] for i in range(len(data))])

    def test_gradients_and_shuffled_candidates(self):
        batch = self.batch
        self.assertEqual(batch['positive_id'].tolist(), [2, 5, 2])
        flipped = dict(batch, item_id=batch['item_id'].flip(1))
        expected = self.model(batch)
        actual = self.model(flipped)
        torch.testing.assert_close(expected['prediction'].flip(1), actual['prediction'])
        torch.manual_seed(42)
        before = self.model.loss(expected)
        torch.manual_seed(42)
        loss = self.model.loss(actual)
        torch.testing.assert_close(before, loss)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        loss.backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum(), 0)
        for p in [self.model.users, self.model.items]:
            self.assertEqual(p.grad[0].count_nonzero(), 0)
        self.assertTrue(all(not b.requires_grad for b in self.model.buffers()))

    def test_agreement_and_ablation(self):
        # First node agrees more with the main task. Second node is an exact tie.
        a = torch.tensor([[1., 0.], [1., 0.]])
        b = torch.tensor([[0., 1.], [1., 0.]])
        torch.testing.assert_close(SimRec._agreement(a, b, a + b), torch.tensor([0.8, 1.2]))
        self.model.adaptive = 0
        self.assertEqual(self.model._weights(None, None, None, None, None), (1., 1.))

    def test_full_objective_without_adaptive_weights(self):
        m = self.model
        m.adaptive = 0
        m.tempsoft, m.tempcd, m.tempsc = 2., 0.7, 1.5
        m.softreg, m.cdreg, m.screg, m.reg = 0.5, 2., 0.7, 0.1
        uid, pos = self.batch['user_id'], self.batch['positive_id']
        us, it = uid.unique(), pos.unique()
        u, i = [x + F.leaky_relu(x @ m.W, 0.5) for x in (m.users, m.items)]
        main = -(u[uid] * i[pos]).sum(1).mean()
        torch.manual_seed(63)
        q = torch.randint(1, 5, (9,))
        a, b = torch.randint(1, 7, (2, 9))

        def prob(users, items):
            scores = users @ items.T
            return torch.sigmoid((scores[q, a] - scores[q, b]) / m.tempsoft)

        soft = F.binary_cross_entropy(prob(u, i), prob(m.teacher_users, m.teacher_items))

        def info_nce(high, raw, ids):
            all_scores = F.normalize(high[ids] + 1e-8) @ F.normalize(raw[1:] + 1e-8).T
            exps = (all_scores / m.tempcd).exp()
            return -(exps[torch.arange(len(ids)), ids - 1] / exps.sum(1)).log().mean()

        cd = info_nce(m.teacher_high_users, m.users, us) + info_nce(m.teacher_high_items, m.items, it)
        sc = sum(((x @ y[1:].T) / m.tempsc).exp().sum(1).log().mean()
                 for x, y in [(u[us], u), (u[us], i), (i[it], i)])
        reg = m.users[1:].norm().square() + m.items[1:].norm().square()
        expected = main + m.softreg * soft + m.cdreg * cd + m.screg * sc + m.reg * reg
        torch.manual_seed(63)
        actual = m.loss(m(self.batch))
        torch.testing.assert_close(actual, expected)

    def test_student_checkpoint_needs_no_teacher(self):
        state = self.model.state_dict()
        self.assertEqual(set(state), {'users', 'items', 'W'})
        self.args.train, self.args.teacher_path = 0, ''
        student = SimRec(self.args, self.corpus).eval()
        student.load_state_dict(state)
        batch = {k: self.batch[k] for k in ('user_id', 'item_id')}
        with torch.no_grad():
            expected = self.model.eval()(batch)['prediction']
            torch.testing.assert_close(student(batch)['prediction'], expected)

    def test_teacher_shape_validation(self):
        self.args.emb_size = 4
        with self.assertRaisesRegex(ValueError, 'teacher users'):
            SimRec(self.args, self.corpus)


if __name__ == '__main__':
    unittest.main()
