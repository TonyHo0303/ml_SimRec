"""Locked, CPU-only test of plain student checkpoints. Only run after selection."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

import full_ranking
from run_ideas import (ROOT, OUT, SELECTION, SEEDS, KEY, TRIALS, DATASETS, result_path,
                       check_inputs, read, SimRec, config, Data, BaseReader, CourseRunner, save_json)
from run import SCALES


@torch.inference_mode()
def sampled(ds, seed, name, corpus, data, hashes, selected):
    trainfile = result_path(ds,seed,name)
    fit = read(trainfile)
    ckpt = trainfile.with_suffix('.pt')
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    dest = OUT/'sampled'/ds/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    record = dest/(name+'.json')
    ranks = record.with_suffix('.npz')
    if record.exists():
        past = read(record)
        assert past['checkpoint_sha256']==sha and past['sha256']==hashes
        assert past['npz_sha256']==hashlib.sha256(ranks.read_bytes()).hexdigest()
        return
    assert fit['sha256']==hashes
    rows = [json.loads(line) for line in trainfile.with_suffix('.jsonl').read_text().splitlines()]
    best = max(rows,key=lambda row:row['dev'][KEY])
    assert best['epoch']==fit['best_epoch'] and len(rows)==fit['epochs']
    # No teacher, auxiliary tables, or training-only layers are needed for replay.
    cfg = config('SimRec',ds,ckpt.parent,'cpu',seed)
    cfg.train,cfg.teacher_path = 0,''
    student = SimRec(cfg,corpus).eval()
    student.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
    runner = CourseRunner(cfg,data)
    val = runner.measure(student,'dev')
    if max(abs(val[k]-fit['dev'][k]) for k in val) > .0005:
        raise AssertionError(f'Validation replay mismatch: {ds} {seed} {name}')
    cal = None
    if name==selected:
        sweep = [(a,runner.measure(student,'dev',a)) for a in SCALES]
        alpha, best_val = max(sweep, key=lambda x:x[1][KEY])
        cal = dict(sweep=sweep,alpha=alpha,dev=best_val)
    test = runner.measure(student,'test',output=ranks)
    if cal:
        cal['test'] = runner.measure(student,'test',alpha)
    with np.load(ranks) as raw:
        r = raw['rank']
        for k in [5,10,20]:
            assert abs(test[f'HR@{k}'] - (r<=k).mean()) < 1e-12
            assert abs(test[f'NDCG@{k}'] - ((r<=k)/np.log2(r+1)).mean()) < 1e-12
        if name=='SimRec' and seed==2024:
            with np.load(trainfile.with_suffix('.npz')) as original:
                for col in ['user','item','rank']:
                    np.testing.assert_array_equal(raw[col],original[col])
    save_json(record,dict(dataset=ds,model=name,seed=seed,dev=val,test=test,calibration=cal,
                          best_epoch=fit['best_epoch'],epochs=fit['epochs'],sha256=hashes,
                          checkpoint_sha256=sha,npz_sha256=hashlib.sha256(ranks.read_bytes()).hexdigest()))
    print('SAMPLED',ds,seed,name,round(test[KEY],6),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['screen','confirm','ablation','both'],default='both')
    job = parser.parse_args()
    torch.set_num_threads(4)
    chosen = read(SELECTION)['winner']
    for ds in DATASETS:
        cfg = config('SimRec', ds, OUT,'cpu',2024)
        hashes = check_inputs(ds,cfg)
        corpus = BaseReader(cfg)
        data = Data(corpus,'cpu')
        splits = full_ranking.user_sets(corpus)
        todo = []
        if job.stage in ('screen','both'):
            todo.extend((2024,n) for n in ('SimRec',*TRIALS))
        if job.stage in ('confirm','both'):
            todo += [(2024,'Switch')] + [(s,n) for s in SEEDS[1:] for n in ('SimRec',chosen)]
        if job.stage in ('ablation','both'):
            todo += [(s,'Switch') for s in SEEDS[1:]]
        for seed,name in todo:
            sampled(ds,seed,name,corpus,data,hashes,chosen)
            full_ranking.evaluate(corpus,splits,ds,seed,name,hashes,256)
    print('EVAL_COMPLETE',job.stage,flush=True)


if __name__=='__main__':
    main()
