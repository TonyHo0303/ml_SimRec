"""Synthetic CPU checks for the six variants. No optimizer or model fitting."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_ideas as ideas
from models.general.SimRec import SimRec
from models.general.SimRecPlus import SimRecPlus, TRIALS, projected_change


class IdeaTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        # Non-contiguous rows, out-of-order interactions, and tied timestamps.
        df = pd.DataFrame({'user_id': [1, 2, 1, 1, 3, 1], 'item_id': [3, 1, 5, 2, 1, 1],
                           'time': [10, 5, 40, 20, 30, 40]}, index=[8, 7, 2, 4, 0, 5])
        self.corpus = SimpleNamespace(n_users=4, n_items=6, data_df={'train': df})
        self.uid, self.pos = (torch.tensor(df[k].tolist()) for k in ('user_id', 'item_id'))
        self.feed = dict(user_id=self.uid, positive_id=self.pos, item_id=self.pos[:, None])
        generator = torch.Generator().manual_seed(777)
        for name, prefixes in [('teacher', ('', 'high_')), ('extra', ('',))]:
            data = {prefix + k: torch.randn(n, 3, generator=generator) * .5
                    for prefix in prefixes for k, n in [('users', 4), ('items', 6)]}
            torch.save(data, self.folder / (name + '.pt'))

    def model(self, name):
        args = SimRecPlus.parse_model_args(argparse.ArgumentParser()).parse_args([
            '--teacher_path', str(self.folder / 'teacher.pt'),
            '--aux_path', str(self.folder / 'extra.pt'),
            '--emb_size', '3', '--top_range', '16', '--tempsoft', '.4'])
        args.train, args.device, args.random_seed, args.variant = 1, torch.device('cpu'), 2024, name
        torch.manual_seed(11)
        return (SimRec if name == 'SimRec' else SimRecPlus)(args, self.corpus)

    def objective(self, m):
        torch.manual_seed(53)
        return m.loss(m(self.feed))

    def test_half_projection_geometry(self):
        kd = torch.tensor([[-4., 3.], [4., 3.], [0., 2.], [3., 1.]])
        ref = torch.tensor([[2., 0.], [2., 0.], [2., 0.], [0., 0.]])
        expected = torch.zeros_like(kd)
        expected[0, 0] = 2.
        torch.testing.assert_close(projected_change(kd, ref), expected)

    def test_project_changes_only_conflicting_embedding_gradients(self):
        base, project = self.model('SimRec'), self.model('Project')
        out = base(self.feed)
        raw = (base.users, base.items)
        torch.manual_seed(53)
        kd = base.softreg * base._prediction_kd(out['u'], out['i']) + base.cdreg * (
            base._embedding_kd(base.teacher_high_users, base.users, self.uid.unique()) +
            base._embedding_kd(base.teacher_high_items, base.items, self.pos.unique()))
        gkd = torch.autograd.grad(kd, raw, retain_graph=True)
        gmain = torch.autograd.grad(-out['prediction'].mean(), raw)
        original, changed = self.objective(base), self.objective(project)
        torch.testing.assert_close(changed, original)
        original.backward()
        changed.backward()
        torch.testing.assert_close(project.W.grad, base.W.grad)
        total_change = 0.
        for p, q, g, r in zip(raw, (project.users, project.items), gkd, gmain):
            direction = F.normalize(r, dim=1)
            opposite = (g * direction).sum(1, keepdim=True).clamp_max(0) * direction
            total_change += opposite.abs().sum().item()
            torch.testing.assert_close(q.grad, p.grad - .5 * opposite, atol=1e-6, rtol=1e-5)
        self.assertGreater(total_change, 0.)

    def test_recency_ties_normalization_and_loss(self):
        base, recent = self.model('SimRec'), self.model('Recency')
        weights = .75 + .5 * .5 ** (torch.tensor([2., 0., 0., 1., 0., 0.]) / 3)
        for u in self.uid.unique():
            weights[self.uid == u] /= weights[self.uid == u].mean()
        idx = torch.searchsorted(recent.keys, self.uid * 6 + self.pos)
        torch.testing.assert_close(recent.importance[idx], weights)
        scores = base(self.feed)['prediction'].flatten()
        expected = self.objective(base) - ((weights - 1) * scores).mean()
        actual = self.objective(recent)
        torch.testing.assert_close(actual, expected)
        expected.backward()
        actual.backward()
        for x, y in zip(recent.parameters(), base.parameters()):
            torch.testing.assert_close(x.grad, y.grad)

    def test_mix_and_tail_soft_targets(self):
        uid = torch.tensor([1, 2, 3, 1])
        ab = torch.tensor([[1, 2, 5, 3], [4, 1, 1, 4]])

        def gap(u, i):
            s = u @ i.T
            return s[uid, ab[0]] - s[uid, ab[1]]

        for variant in ('Mix', 'Tail', 'Switch'):
            with self.subTest(variant=variant):
                m = self.model(variant)
                m.top_range = len(uid)
                u, i = m.encode()
                g = gap(m.teacher_users, m.teacher_items)
                if variant in ('Mix','Switch'):
                    alt = gap(m.aux_users, m.aux_items)
                    target = (alt/.4).sigmoid() if variant=='Switch' else .25*(g/.4).sigmoid() + .75*(alt/.4).sigmoid()
                else:
                    pop = torch.tensor([0., 3., 1., 1., 0., 1.]).log1p()
                    torch.testing.assert_close(m.pop, pop)
                    target = ((g - .15 * (pop[ab[0]] - pop[ab[1]])) / .4).sigmoid()
                with patch('torch.randint', side_effect=[uid, ab]):
                    actual = m._prediction_kd(u, i)
                expected = F.binary_cross_entropy_with_logits(gap(u, i) / .4, target)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, u)[0],
                                           torch.autograd.grad(expected, u)[0])

    def test_boundary_warmup_and_partial_replacement(self):
        for variant in ('Boundary', 'Consensus'):
            with self.subTest(variant=variant):
                m = self.model(variant)
                m.clicked = torch.zeros((4, 6), dtype=torch.bool)
                m.clicked[self.uid, self.pos] = True
                hard = tuple(torch.tensor([x]) for x in (2, 4, 5))
                with patch('models.general.boundary_sampling.mine_pairs', return_value=hard) as mine:
                    torch.testing.assert_close(self.objective(m), self.objective(self.model('SimRec')))
                    mine.assert_not_called()
                    m.epoch_no = 2
                    u, i = m.encode()
                    torch.manual_seed(53)
                    actual = m._prediction_kd(u, i)
                    self.assertEqual((m.hard_pairs, m.steps), (1, 1))
                    call = mine.call_args.args
                    self.assertIs(call[6], m.clicked)
                    self.assertEqual(call[7], m.top_range // 4)
                    self.assertIs(call[4], getattr(m, 'aux_users', None))
                    self.assertEqual(call[4] is not None, variant == 'Consensus')
                gen = torch.Generator().manual_seed(53)
                uid = torch.randint(1, 4, (16,), generator=gen)
                a, b = torch.randint(1, 6, (2, 16), generator=gen)
                uid[0], a[0], b[0] = 2, 4, 5
                teacher = m.teacher_users @ m.teacher_items.T
                student = u @ i.T
                target = ((teacher[uid, a] - teacher[uid, b]) / .4).sigmoid()
                expected = F.binary_cross_entropy_with_logits((student[uid, a] - student[uid, b]) / .4, target)
                torch.testing.assert_close(actual, expected)

    def test_all_variants_export_plain_student_weights(self):
        plain = self.model('SimRec').eval()
        for name in (*TRIALS, 'Switch'):
            with self.subTest(name=name):
                m = self.model(name)
                self.objective(m).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
                self.assertEqual(set(m.state_dict()), {'users', 'items', 'W'})
                plain.load_state_dict(m.state_dict())
                with torch.no_grad():
                    torch.testing.assert_close(plain(self.feed)['prediction'], m.eval()(self.feed)['prediction'])

    def test_screen_uses_relative_dev_gain_and_locks_selection(self):
        # Mix wins on mean relative gain, Tail wins on absolute gain.
        selection = self.folder / 'selection.json'
        with patch.object(ideas, 'BASE', self.folder / 'base'), patch.object(ideas, 'OUT', self.folder / 'out'), \
                patch.object(ideas, 'SELECTION', selection), redirect_stdout(io.StringIO()):
            for name in ('SimRec', *TRIALS):
                scores = {'Mix': [.35, .14], 'Tail': [.47, .10]}.get(name, [.40, .10])
                for ds, score in zip(ideas.DATASETS, scores):
                    path = ideas.result_path(ds, 2024, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({'dev': {ideas.KEY: score}}))
            ideas.select()
            self.assertEqual(ideas.read(selection)['winner'], 'Mix')
            path = ideas.result_path(ideas.DATASETS[0], 2024, 'Tail')
            path.write_text(json.dumps({'dev': {ideas.KEY: .8}}))
            with self.assertRaises(ValueError):
                ideas.select()


if __name__ == '__main__':
    unittest.main()
