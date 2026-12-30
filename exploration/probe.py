"""Validation only. No fitting. Uses the existing, frozen seed-2024 checkpoints."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ReChorus/src'))
from helpers.BaseRunner import BaseRunner
from models.general.LightGCN import LightGCN

torch.set_num_threads(4)


def z(scores):
    return (scores - scores.mean(1, keepdim=True)) / scores.std(1, keepdim=True).clamp_min(1e-7)


def ndcg(scores):
    rank = (scores >= scores[:, :1]).sum(1).numpy()
    return (rank <= 10) / np.log2(rank + 1)


def bootstrap(users, delta):
    # Cluster bootstrap over validation users, preserving within-user dependence.
    _, idx, n = np.unique(users, return_inverse=True, return_counts=True)
    total = np.bincount(idx, weights=delta)
    rng = np.random.default_rng(2024)
    boot = []
    for _ in range(40):
        pick = rng.integers(0, len(n), (50, len(n)))
        boot.extend(total[pick].sum(1) / n[pick].sum(1))
    return np.percentile(boot, [2.5, 97.5]).tolist()


@torch.no_grad()
def probe(name):
    data = ROOT/'ReChorus/data'/name
    model = ROOT/'experiments/main'/name/'2024'
    train = pd.read_csv(data/'train.csv', sep='\t')
    val = pd.read_csv(data/'dev.csv', sep='\t')
    users = torch.as_tensor(val.user_id.to_numpy())
    items = torch.tensor(np.column_stack((val.item_id, val.neg_items.map(json.loads).tolist())))
    def load(key):
        return torch.load(model/(key+'.pt'), map_location='cpu', weights_only=True)
    def score(u,i):
        return torch.cat([(u[ix, None] * i[ids]).sum(-1)
                          for ix, ids in zip(users.split(2048),items.split(2048))])
    student, mf, teacher = map(load, ['SimRec','BPRMF','teacher_features'])
    def project(x):
        return x + F.leaky_relu(x @ student['W'], negative_slope=0.5)
    su, si = map(project, (student['users'], student['items']))
    args = SimpleNamespace(emb_size=32, n_layers=2, device='cpu', model_path='', buffer=0,
                           num_neg=1, dropout=0., test_all=0)
    corpus = SimpleNamespace(n_users=len(su), n_items=len(si),
                             train_clicked_set=train.groupby('user_id').item_id.agg(set).to_dict())
    lgcn = LightGCN(args,corpus).eval()
    lgcn.load_state_dict(load('LightGCN'))
    gu, gi = torch.stack(lgcn.encoder.propagate()).mean(0).split([len(su),len(si)])
    scores = {'SimRec':score(su,si), 'BPRMF':score(mf['u_embeddings.weight'],mf['i_embeddings.weight']),
              'LightGCN':score(gu,gi),'Teacher':score(teacher['users'],teacher['items'])}
    for key in list(scores):
        upstream = 'SimRecTeacher' if key=='Teacher' else key
        ref = json.loads((model/(upstream+'.json')).read_text())['dev']['NDCG@10']
        assert abs(ndcg(scores[key]).mean()-ref)<1e-5
    # Same mixing ratio per corpus, no search across weights.
    for key in ['LightGCN','Teacher','SimRec']:
        scores[key+'+BPRMF'] = 0.5*z(scores[key]) + 0.5*z(scores['BPRMF'])
    # Build interest vectors exclusively from train interactions, equal weights for ties.
    ti, tu = (torch.tensor(train[col].to_numpy()) for col in ['item_id','user_id'])
    days = train.groupby('user_id').time.rank(method='dense',ascending=False).to_numpy() - 1
    unit = F.normalize(si)
    for label, weights in [('all_history',np.ones(len(days))),('recent_history',np.exp2(-days/3))]:
        hist = torch.zeros_like(su)
        hist.index_add_(0,tu,unit[ti]*torch.tensor(weights,dtype=hist.dtype)[:,None])
        hist_scores = score(F.normalize(hist),unit)
        scores['SimRec+'+label] = 0.8*z(scores['SimRec']) + 0.2*z(hist_scores)
    out = {}
    for k,v in scores.items():
        metrics = BaseRunner.evaluate_method(v.numpy(),[10],['NDCG','HR'])
        diff = ndcg(v)-ndcg(scores['SimRec'])
        out[k] = dict(**metrics, delta_vs_simrec=diff.mean(),
                      paired_ci95=bootstrap(users.numpy(),diff) if '+' in k else None)
        print(name,k, out[k],flush=True)
    return out


if __name__ == '__main__':
    out = {ds:probe(ds) for ds in ['Grocery_and_Gourmet_Food','MovieLens_1M']}
    Path(__file__).with_name('validation.json').write_text(json.dumps(out,indent=2)+'\n')
