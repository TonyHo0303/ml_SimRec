"""Compare the complete adaptive loss and its gradients with HKUDS/SimRec.

Run with python tests/check_upstream.py from simrec_course. Uses CPU only.
No author checkpoints, training data or optimizer steps are needed.
"""
import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'references' / 'SimRec' / 'methods' / 'SimRec'
if not (UPSTREAM / 'Model.py').is_file():
    raise FileNotFoundError(f'Expected the HKUDS/SimRec source tree at {UPSTREAM}')

sys.path[:0] = [str(ROOT / 'ReChorus' / 'src'), str(UPSTREAM)]
from models.general.SimRec import SimRec
from Model import Model
from Params import args


class FrozenTeacher(torch.nn.Module):
    """Supply the same synthetic layer outputs to both implementations."""

    def __init__(self):
        super().__init__()
        self.layers = [torch.randn(args.user + args.item, args.latdim) * 0.3 for _ in range(3)]

    def forward(self, adj, getMultOrder=False):
        if getMultOrder:
            return self.layers
        return sum(self.layers).split((args.user, args.item))

    def pairPredictwEmbeds(self, u, i, uid, a, b):
        return (u[uid] * i[a]).sum(-1) - (u[uid] * i[b]).sum(-1)


def check():
    args.user, args.item, args.latdim, args.topRange = 5, 7, 4, 15
    args.tempsoft, args.tempcd, args.tempsc = 1.5, 0.7, 1.5
    torch.manual_seed(44)
    ref = Model(FrozenTeacher())
    with tempfile.TemporaryDirectory() as directory:
        users, items = ref.teacher(None)
        hu, hi = ref.teacher.layers[2].split((args.user, args.item))
        keys = ('users', 'items', 'high_users', 'high_items')
        # The author uses zero-based IDs. ReChorus reserves zero for padding.
        path = Path(directory) / 'teacher.pt'
        torch.save({k: F.pad(x, (0, 0, 1, 0)) for k, x in zip(keys, (users, items, hu, hi))}, path)
        cfg = SimRec.parse_model_args(argparse.ArgumentParser()).parse_args([
            '--teacher_path', str(path), '--emb_size', '4', '--top_range', '15',
            '--tempsoft', '1.5', '--tempcd', '0.7', '--tempsc', '1.5'])
        cfg.train, cfg.device = 1, 'cpu'
        model = SimRec(cfg, SimpleNamespace(n_users=6, n_items=8))

    with torch.no_grad():
        model.users[1:].copy_(ref.student.uEmbeds)
        model.items[1:].copy_(ref.student.iEmbeds)
        model.W.copy_(ref.student.MLP.W)
    uid, pos = torch.tensor([0, 2, 2, 3, 4]), torch.tensor([0, 2, 3, 3, 6])
    torch.manual_seed(31)
    # calcLoss only needs zero_grad from its last argument. A module suffices.
    expected, _ = ref.calcLoss(None, uid, pos, None, ref)
    ref.zero_grad()
    expected.backward()
    torch.manual_seed(31)
    actual = model.loss(model({'user_id': uid + 1, 'item_id': pos[:, None] + 1,
                               'positive_id': pos + 1}))
    actual.backward()

    for name, source, port in [
        ('loss', expected, actual),
        ('users.grad', ref.student.uEmbeds.grad, model.users.grad[1:]),
        ('items.grad', ref.student.iEmbeds.grad, model.items.grad[1:]),
        ('W.grad', ref.student.MLP.W.grad, model.W.grad),
    ]:
        print(f'{name:12s} max absolute error = {(source - port).abs().max().item():.8g}')
        # Upstream adds small constants inside logarithms. The port uses stable
        # BCEWithLogits, cross-entropy and logsumexp instead.
        torch.testing.assert_close(port, source, rtol=0, atol=1e-5)


if __name__ == '__main__':
    check()
