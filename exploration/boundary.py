"""Probe top-10 decision errors on the existing dev sets. No updates or test reads."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


@torch.no_grad()
def probe(name):
    ds = ROOT/'ReChorus/data'/name
    model = ROOT/'experiments/main'/name/'2024'
    frame = pd.read_csv(ds/'dev.csv',sep='\t')
    u = torch.as_tensor(frame.user_id.to_numpy())
    items = torch.tensor(np.column_stack((frame.item_id, frame.neg_items.map(json.loads).tolist())))
    def score(x, y):
        return torch.cat([(x[users, None]*y[ids]).sum(-1)
                          for users, ids in zip(u.split(1024),items.split(1024))]).numpy()
    t = torch.load(model/'teacher_features.pt',map_location='cpu',weights_only=True)
    s = torch.load(model/'SimRec.pt',map_location='cpu',weights_only=True)
    def project(x):
        return x + F.leaky_relu(x @ s['W'], negative_slope=.5)
    teacher = score(t['users'],t['items'])
    student = score(project(s['users']),project(s['items']))
    mf = torch.load(model/'BPRMF.pt',map_location='cpu',weights_only=True)
    aux = score(mf['u_embeddings.weight'],mf['i_embeddings.weight'])
    tr, sr = [(a>=a[:,:1]).sum(1) for a in (teacher,student)]
    # Sort by teacher only, not by the true label. Ignore equal scores on either side.
    perm = np.argsort(-teacher,axis=1,kind='stable')
    tt, ss = (np.take_along_axis(a,perm,axis=1) for a in (teacher,student))
    def disagreement(left, right):
        flipped = total = 0
        for i in range(0,len(tt),256):
            a = tt[i:i+256]
            b = ss[i:i+256]
            ok = (a[:,left] > a[:,right]) & (b[:,left] != b[:,right])
            total += int(ok.sum())
            flipped += int(((b[:,left] < b[:,right]) & ok).sum())
        return dict(reversed=flipped, pairs=total, rate=flipped/total)
    left, right = np.triu_indices(100,1)
    lower, upper = np.meshgrid(np.arange(5,10), np.arange(10,15))
    # Only for diagnosis: a known dev target in each pair tells us which ranking wins.
    # Actual distillation would not use dev positives, negatives or group outcomes.
    gt = np.take_along_axis(np.broadcast_to(np.arange(100),perm.shape),perm,axis=1)
    bb = np.take_along_axis(aux,perm,axis=1)
    l,r = lower.ravel(),upper.ravel()
    has_target = (gt[:,l]==0) | (gt[:,r]==0)
    conflict = has_target & (tt[:,l]>tt[:,r]) & (ss[:,l]<ss[:,r])
    def preference_stats(select):
        mask = conflict & select
        wins = mask & (gt[:,l]==0)
        return dict(pairs=int(mask.sum()),queries=int(mask.any(1).sum()),
                    users=int(np.unique(u.numpy()[mask.any(1)]).size),
                    teacher_correct=int(wins.sum()),teacher_accuracy=float(wins.sum()/mask.sum()))
    return dict(teacher_supported=preference_stats(bb[:,l]>bb[:,r]),
                teacher_opposed=preference_stats(bb[:,l]<bb[:,r]),
                queries=len(tr),teacher_only=int(((tr<=10)&(sr>10)).sum()),
                student_only=int(((sr<=10)&(tr>10)).sum()),
                both_hit=int(((tr<=10)&(sr<=10)).sum()),
                both_miss=int(((tr>10)&(sr>10)).sum()),
                all_pairs=disagreement(left, right),
                cross_6_10_vs_11_15=disagreement(lower.ravel(),upper.ravel()))


if __name__=='__main__':
    out = {d:probe(d) for d in ('Grocery_and_Gourmet_Food','MovieLens_1M')}
    text = json.dumps(out,indent=2)
    print(text)
    Path(__file__).with_name('boundary.json').write_text(text+'\n')
