"""Author-style teacher for SimRec, using ReChorus LightGCN's graph encoder."""
import torch
from models.general.LightGCN import LightGCN


class SimRecTeacher(LightGCN):
    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--teacher_reg', type=float, default=1e-7)
        return LightGCN.parse_model_args(parser)

    def _base_init(self, args, corpus):
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.teacher_reg = args.teacher_reg
        if self.n_layers < 2:
            raise ValueError("High-order distillation needs at least two layers")
        self.norm_adj = self.build_adjmat(self.user_num, self.item_num,
                                          corpus.train_clicked_set, selfloop_flag=True)
        self._base_define_params()

    def forward(self, feed_dict):
        # SimRec sums layer outputs, while the comparison LightGCN averages them.
        features = sum(self.encoder.propagate())
        users = features[feed_dict['user_id']]
        items = features[feed_dict['item_id'] + self.user_num]
        return {'prediction': (users[:, None, :] * items).sum(dim=-1)}

    def loss(self, out_dict):
        penalty = sum(w[1:].square().sum() for w in self.encoder.embedding_dict.values())
        return super().loss(out_dict) + self.teacher_reg * penalty

    @torch.no_grad()
    def export(self, path):
        layers = self.encoder.propagate()
        full, high = sum(layers), sum(layers[2:])
        payload = {}
        for prefix, table in (('', full), ('high_', high)):
            users, items = table.cpu().split([self.user_num, self.item_num])
            users[0].zero_()
            items[0].zero_()
            payload[prefix + 'users'] = users
            payload[prefix + 'items'] = items
        torch.save(payload, path)
