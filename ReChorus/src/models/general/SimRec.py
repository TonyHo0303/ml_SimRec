"""SimRec (Xia et al., WWW 2023), a graph-free student for ReChorus.

Adapted from HKUDS/SimRec, methods/SimRec/{Model.py, Utils/Utils.py}.
Teacher embeddings are precomputed from the training graph and held fixed.
ReChorus reserves ID 0, so it must never be sampled or included in a denominator.
"""
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import GeneralModel


class SimRec(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'batch_size', 'adaptive', 'cdreg', 'softreg', 'screg']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--teacher_path', default='', help='Frozen teacher tensors for training')
        parser.add_argument('--emb_size', type=int, default=32)
        parser.add_argument('--adaptive', type=int, choices=[0, 1], default=1,
                            help='Use per-node gradient agreement to weight regularization')
        parser.add_argument('--top_range', type=int, default=100000,
                            help='Number of uniform triplets per distillation step')
        parser.add_argument('--cdreg', type=float, default=0.01)
        parser.add_argument('--softreg', type=float, default=1.0)
        parser.add_argument('--screg', type=float, default=1.0)
        parser.add_argument('--reg', type=float, default=1e-7)
        parser.add_argument('--tempsoft', type=float, default=0.03)
        parser.add_argument('--tempcd', type=float, default=0.1)
        parser.add_argument('--tempsc', type=float, default=1.0)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.adaptive = args.adaptive
        self.top_range = args.top_range
        self.cdreg, self.softreg, self.screg = args.cdreg, args.softreg, args.screg
        self.reg = args.reg
        self.tempsoft, self.tempcd, self.tempsc = args.tempsoft, args.tempcd, args.tempsc
        if min(self.tempsoft, self.tempcd, self.tempsc) <= 0 or self.top_range < 1:
            raise ValueError('Temperatures and top_range must be positive')

        self.users = nn.Parameter(torch.zeros(self.user_num, self.emb_size))
        self.items = nn.Parameter(torch.zeros(self.item_num, self.emb_size))
        self.W = nn.Parameter(torch.empty(self.emb_size, self.emb_size))
        nn.init.xavier_uniform_(self.users[1:])
        nn.init.xavier_uniform_(self.items[1:])
        nn.init.xavier_uniform_(self.W)

        if args.train:
            if not args.teacher_path:
                raise ValueError('SimRec training requires --teacher_path')
            teacher = torch.load(args.teacher_path, map_location='cpu', weights_only=True)
            for name, size in [('users', self.user_num), ('items', self.item_num),
                               ('high_users', self.user_num), ('high_items', self.item_num)]:
                if name not in teacher or teacher[name].shape != (size, self.emb_size):
                    raise ValueError(f'Expected teacher {name} of shape {(size, self.emb_size)}')
                tensor = teacher[name].detach().float()
                if not torch.isfinite(tensor).all():
                    raise ValueError(f'Non-finite teacher tensor {name}')
                self.register_buffer('teacher_' + name, tensor, persistent=False)

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)
            # BaseRunner shuffles item_id before forward, but restores only predictions.
            feed['positive_id'] = self.data['item_id'][index]
            return feed

    def encode(self):
        """Equation 5. Both tables share the same residual projection."""
        def project(x):
            return x + F.leaky_relu(x @ self.W, negative_slope=0.5)

        return project(self.users), project(self.items)

    def forward(self, feed_dict):
        u, i = self.encode()
        uid, iid = feed_dict['user_id'], feed_dict['item_id']
        out = {'prediction': (u[uid, None, :] * i[iid]).sum(-1)}
        if self.training:
            out.update(user_id=uid, positive_id=feed_dict['positive_id'], u=u, i=i)
        return out

    def _prediction_kd(self, u, i):
        # Equations 6–7. Neither candidate is required to be an observed interaction.
        uid = torch.randint(1, self.user_num, (self.top_range,), device=u.device)
        a, b = torch.randint(1, self.item_num, (2, self.top_range), device=i.device)

        def logits(users, items):
            return (users[uid] * (items[a] - items[b])).sum(-1) / self.tempsoft

        target = logits(self.teacher_users, self.teacher_items).sigmoid()
        return F.binary_cross_entropy_with_logits(logits(u, i), target)

    def _embedding_kd(self, high, raw, ids):
        # Equation 8. Teacher anchors, all same-type raw student embeddings as keys.
        query = F.normalize(high[ids] + 1e-8, dim=1)
        keys = F.normalize(raw[1:] + 1e-8, dim=1)
        logits = (query @ keys.T) / self.tempcd
        return F.cross_entropy(logits, ids - 1)

    @staticmethod
    def _agreement(g1, g2, main):
        # The authors normalize each gradient before comparing dot products (Eq. 10).
        def cosine(x, y):
            return (F.normalize(x, dim=1) * F.normalize(y, dim=1)).sum(1)

        return torch.where(cosine(g1 + g2, main) > cosine(g1, g2), 0.8, 1.2)

    def _weights(self, pred_kd, embed_kd, main, users, items):
        if not self.adaptive:
            return 1.0, 1.0

        def node_grads(loss):
            du, di = torch.autograd.grad(loss, (self.users, self.items), retain_graph=True)
            return du[users], di[items]

        # Gradients are measured on the weighted losses and detached from the update.
        gu, gi = zip(*(node_grads(term) for term in (pred_kd, embed_kd, main)))
        return self._agreement(*gu), self._agreement(*gi)

    def _contrast(self, anchors, table, weights):
        # Equation 9. The full denominator includes the anchor for same-type pairs.
        logits = (anchors @ table[1:].T) / self.tempsc
        return (torch.logsumexp(logits, dim=1) * weights).mean()

    def loss(self, out_dict):
        """Equation 12. Only the teacher was trained with BPR."""
        uid, pos = out_dict['user_id'], out_dict['positive_id']
        u, i = out_dict['u'], out_dict['i']
        users, items = torch.unique(uid), torch.unique(pos)
        main = -(u[uid] * i[pos]).sum(-1).mean()
        pred_kd = self.softreg * self._prediction_kd(u, i)
        embed_kd = self.cdreg * (
            self._embedding_kd(self.teacher_high_users, self.users, users)
            + self._embedding_kd(self.teacher_high_items, self.items, items)
        )
        wu, wi = self._weights(pred_kd, embed_kd, main, users, items)
        contrast = self.screg * (
            self._contrast(u[users], i, wu)
            + self._contrast(u[users], u, wu)
            + self._contrast(i[items], i, wi)
        )
        l2 = self.reg * (self.users[1:].square().sum() + self.items[1:].square().sum())
        return main + pred_kd + embed_kd + contrast + l2
