"""Student-only SimRec experiments. All methods keep the same deployment weights."""
from pathlib import Path

import torch
from torch.nn import functional as F
from models.general.SimRec import SimRec

TRIALS = ('Mix', 'Recency', 'Tail', 'Project', 'Boundary', 'Consensus')


def projected_change(kd, reference):
    """Half projection of the component of kd opposed to the reference, per node."""
    dot = (kd * reference).sum(1, keepdim=True)
    return -0.5 * dot.clamp_max(0) * reference / reference.square().sum(1, keepdim=True).clamp_min(1e-20)


class SimRecPlus(SimRec):
    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--variant', choices=(*TRIALS, 'Switch'), default='Recency')
        parser.add_argument('--aux_path', default='', help='Two frozen additional prediction tables')
        return SimRec.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.variant = args.variant
        self.epoch_no = 1
        self.steps = self.hard_pairs = 0
        self.sampler = None
        self.mining_seed = int(args.random_seed) + 871
        if not args.train:
            return
        def frozen(key, value):
            self.register_buffer(key, value, persistent=False)
        if self.variant in ('Consensus', 'Mix', 'Switch'):
            aux = torch.load(Path(args.aux_path), map_location='cpu', weights_only=True)
            for key in ('users', 'items'):
                tensor = aux[key]
                if tensor.shape != getattr(self, key).shape or not torch.isfinite(tensor).all():
                    raise ValueError('Invalid auxiliary teacher table')
                frozen('aux_' + key, tensor.detach())
        if self.variant in ('Boundary', 'Consensus'):
            self.clicked = None  # Set by the experiment runner, using training data only.
        if self.variant in ('Recency', 'Tail'):
            df = corpus.data_df['train']
            uid = torch.as_tensor(df.user_id.to_numpy(), dtype=torch.long)
            iid = torch.as_tensor(df.item_id.to_numpy(), dtype=torch.long)
            if self.variant == 'Tail':
                frozen('pop', torch.bincount(iid, minlength=self.item_num).float().log1p())
            else:
                age = df.groupby('user_id').time.rank(method='dense', ascending=False) - 1
                weights = 0.75 + 0.5 * (0.5 ** (age / 3))
                weights /= weights.groupby(df.user_id).transform('mean')
                # O(number of observed interactions), no dense floating point matrix.
                key, perm = (uid * self.item_num + iid).sort()
                if (key[1:] == key[:-1]).any():
                    raise ValueError('Recency variant requires unique train pairs')
                frozen('keys', key)
                frozen('importance', torch.as_tensor(weights.to_numpy(), dtype=torch.float32)[perm])

    def _prediction_kd(self, u, i):
        if self.variant in ('Recency', 'Project'):
            return super()._prediction_kd(u, i)
        uid = torch.randint(1, self.user_num, (self.top_range,), device=u.device)
        a, b = torch.randint(1, self.item_num, (2, self.top_range), device=i.device)
        if self.variant in ('Boundary', 'Consensus') and self.epoch_no > 1:
            from models.general.boundary_sampling import mine_pairs
            if self.sampler is None:
                self.sampler = torch.Generator(device=u.device).manual_seed(self.mining_seed)
            with torch.no_grad():
                hard = mine_pairs(u, i, self.teacher_users, self.teacher_items,
                                  getattr(self, 'aux_users', None), getattr(self, 'aux_items', None),
                                  self.clicked, self.top_range // 4, self.sampler)
                n = hard[0].numel()
                for dest, source in zip((uid, a, b), hard):
                    dest[:n].copy_(source)
                self.hard_pairs += n
                self.steps += 1
        def gap(us, it):
            return (us[uid] * (it[a] - it[b])).sum(-1)
        with torch.no_grad():
            g = gap(self.teacher_users, self.teacher_items)
            if self.variant == 'Tail':
                g = g - 0.15 * (self.pop[a] - self.pop[b])
            target = (g / self.tempsoft).sigmoid()
            if self.variant in ('Mix', 'Switch'):
                alt = (gap(self.aux_users, self.aux_items) / self.tempsoft).sigmoid()
                target = alt if self.variant == 'Switch' else 0.25 * target + 0.75 * alt
        return F.binary_cross_entropy_with_logits(gap(u, i) / self.tempsoft, target)

    def _weights(self, pred_kd, embed_kd, main, users, items):
        if self.variant != 'Project':
            return super()._weights(pred_kd, embed_kd, main, users, items)
        def grads(loss):
            return torch.autograd.grad(loss, (self.users, self.items), retain_graph=True)
        g1, g2, gm = [grads(term) for term in (pred_kd, embed_kd, main)]
        self._adjust = tuple(projected_change(a+b, c) for a,b,c in zip(g1,g2,gm))
        return tuple(self._agreement(g1[k][ix], g2[k][ix], gm[k][ix])
                     for k, ix in enumerate((users, items)))

    def loss(self, out):
        value = super().loss(out)
        if self.variant == 'Recency':
            uid, iid = out['user_id'], out['positive_id']
            idx = torch.searchsorted(self.keys, uid * self.item_num + iid)
            score = (out['u'][uid] * out['i'][iid]).sum(-1)
            value = value - ((self.importance[idx] - 1) * score).mean()
        if self.variant == 'Project':
            # Add a first-order update without changing the scalar loss or differentiating gradients.
            for param, delta in zip((self.users, self.items), self._adjust):
                value = value + ((param - param.detach()) * delta).sum()
            del self._adjust
        return value
