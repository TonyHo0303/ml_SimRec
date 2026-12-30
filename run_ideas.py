"""Screen students on dev, then repeat the selected method with two fresh student seeds."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from run import (ROOT, BaseReader, CourseRunner, Data, LightGCN, SimRec, SCALES,
                 DATASETS, config, save_json, utils, verify_gpu)
from models.general.SimRecPlus import SimRecPlus, TRIALS

BASE = ROOT / 'experiments/main'
OUT = ROOT / 'experiments/ideas'
KEY = 'NDCG@10'
SEEDS = [2024, 2025, 2026]
LIMITS = dict(zip(DATASETS, [50, 24]))
PATIENCE, MIN_EPOCH = 6, 11
SELECTION = OUT / 'selection.json'


def read(p):
    return json.loads(p.read_text())


def base_path(ds):
    return BASE / ds / '2024'


def result_path(ds, seed, name):
    root = BASE if seed == 2024 and name == 'SimRec' else OUT
    return root / ds / str(seed) / (name + '.json')


def check_inputs(ds, cfg):
    digests = {k: hashlib.sha256((Path(cfg.path)/ds/(k+'.csv')).read_bytes()).hexdigest()
               for k in ('train', 'dev', 'test')}
    for model in ('LightGCN','BPRMF','SimRecTeacher','SimRec'):
        assert digests == read(base_path(ds) / f'{model}.json')['sha256']
    return digests


@torch.no_grad()
def auxiliary(ds, corpus, folder):
    source = base_path(ds)
    best = max(('BPRMF', 'LightGCN'), key=lambda m: read(source / (m+'.json'))['dev'][KEY])
    for kind in {'BPRMF', best}:
        dest = folder / (kind + '.pt')
        if dest.exists():
            continue
        state = torch.load(source / (kind+'.pt'), map_location='cpu', weights_only=True)
        if kind == 'BPRMF':
            u,i = state['u_embeddings.weight'], state['i_embeddings.weight']
        else:
            cfg = config('LightGCN',ds,source,'cpu',2024)
            m = LightGCN(cfg,corpus).eval()
            m.load_state_dict(state)
            u,i = torch.stack(m.encoder.propagate()).mean(0).split([corpus.n_users,corpus.n_items])
        torch.save({'users':u,'items':i}, dest)
    return best


def create(name, ds, seed, data, corpus, best, device):
    folder = OUT/ds/str(seed)
    args = config('SimRec',ds,folder,device,seed)
    args.teacher_path = str(base_path(ds)/'teacher_features.pt')
    args.model_path = str(folder/(name+'.pt'))
    args.variant = name
    args.aux_path = str(OUT/ds/'frozen'/((best if name in ('Mix', 'Switch') else 'BPRMF')+'.pt'))
    args.epoch, args.early_stop = LIMITS[ds], PATIENCE
    utils.init_seed(seed)
    cls = SimRec if name=='SimRec' else SimRecPlus
    m = cls(args,corpus).to(device)
    if name in ('Boundary','Consensus'):
        m.clicked = data.clicked
    return m,CourseRunner(args,data)


def preflight(model, runner, name):
    model.train()
    model.epoch_no = 2
    model.top_range = 1024
    uid,pos = runner.data.train[:64].T
    loss = model.loss(model(dict(user_id=uid, positive_id=pos, item_id=pos[:,None])))
    loss.backward()
    assert torch.isfinite(loss) and set(model.state_dict()) == {'users','items','W'}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if name in ('Boundary','Consensus'):
        assert 0 < model.hard_pairs <= 256
    print('CPU_CHECK',name,float(loss.detach()),flush=True)


def fit_variant(name, ds, seed, m, runner, info, best_aux, digests):
    result = result_path(ds, seed, name)
    assert BASE not in result.parents
    result.parent.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    best, epoch_best = -np.inf,0
    with result.with_suffix('.jsonl').open('w') as log:
        for epoch in range(1,LIMITS[ds]+1):
            m.epoch_no = epoch
            m.hard_pairs = m.steps = 0
            loss = runner.fit(m,epoch)
            dev = runner.measure(m,'dev')
            hard = m.hard_pairs/(max(1,m.steps)*m.top_range)
            if dev[KEY] > best:
                best, epoch_best = dev[KEY], epoch
                best_dev = dev
                m.save_model()
            row = dict(epoch=epoch,dev=dev,loss=loss,hard_fraction=hard,elapsed_s=time.perf_counter()-start)
            print(json.dumps(row),file=log,flush=True)
            print(f'{ds} {seed} {name} ep={epoch} loss={loss:.5f} dev={dev[KEY]:.6f} '
                  f'best={epoch_best} hard={hard:.3%} elapsed={row["elapsed_s"]:.2f}s',flush=True)
            if epoch >= MIN_EPOCH and epoch-epoch_best >= PATIENCE:
                break
    m.load_state_dict(torch.load(m.model_path,map_location=m.device,weights_only=True))
    assert abs(runner.measure(m,'dev')[KEY]-best) < 1e-6
    record = dict(model=name,dataset=ds,seed=seed,teacher_seed=2024,dev=best_dev,
                  best_epoch=epoch_best,epochs=epoch,patience=PATIENCE,min_epoch=MIN_EPOCH,
                  max_epoch=LIMITS[ds],seconds=row['elapsed_s'],device=info,
                  sha256=digests,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                  aux_teacher={'Mix':best_aux,'Switch':best_aux,'Consensus':'BPRMF'}.get(name))
    save_json(result,record)
    print('FINISHED_DEV',ds,seed,name,best,flush=True)


def select():
    values = {name:{ds:read(result_path(ds,2024,name))['dev'][KEY] for ds in DATASETS}
              for name in ('SimRec', *TRIALS)}
    scores = {name:float(np.mean([values[name][ds]/values['SimRec'][ds]-1 for ds in DATASETS]))
              for name in TRIALS}
    entry = dict(rule='maximum mean relative dev NDCG@10 change across datasets, seed 2024',
                 values=values, gains=scores, winner=max(TRIALS,key=scores.get))
    if SELECTION.exists() and read(SELECTION)!=entry:
        raise ValueError('Screen changed since the first selection')
    save_json(SELECTION, entry)
    print(json.dumps(entry, indent=2))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['preflight','screen','select','confirm','ablation'])
    cli.add_argument('--dataset',choices=DATASETS)
    job = cli.parse_args()
    if job.stage=='select':
        return select()
    cpu = job.stage=='preflight'
    device = torch.device('cpu' if cpu else 'cuda')
    if not cpu:
        assert job.dataset
        info = verify_gpu()
        save_json(OUT/f"device_{info['gpu']}_{job.stage}.json",info)
    for ds in ([job.dataset] if job.dataset else DATASETS):
        cfg = config('SimRec',ds,base_path(ds),device,2024)
        digests = check_inputs(ds,cfg)
        corpus = BaseReader(cfg)
        data = Data(corpus,device)
        frozen = OUT/ds/'frozen'
        frozen.mkdir(parents=True,exist_ok=True)
        best = auxiliary(ds,corpus,frozen)
        print('AUXILIARY',ds,best,flush=True)
        if job.stage=='ablation':
            assert read(SELECTION)['winner'] in TRIALS
            todo = [(s,'Switch') for s in SEEDS[1:]]
        elif job.stage=='confirm':
            todo = [(2024,'Switch')] + [(s,n) for s in SEEDS[1:] for n in ('SimRec', read(SELECTION)['winner'])]
        else:
            todo = [(2024,n) for n in (('SimRec',*TRIALS,'Switch') if cpu else TRIALS)]
        for seed,name in todo:
            dest = result_path(ds,seed,name)
            if not cpu and dest.exists():
                assert read(dest)['sha256']==digests and dest.with_suffix('.pt').exists()
                print('SKIP completed',dest,flush=True)
                continue
            m,runner = create(name,ds,seed,data,corpus,best,device)
            if cpu:
                preflight(m,runner,name)
            else:
                fit_variant(name,ds,seed,m,runner,info,best,digests)
            del m,runner
            gc.collect()
            if not cpu:
                torch.cuda.empty_cache()
    print(job.stage.upper()+'_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
