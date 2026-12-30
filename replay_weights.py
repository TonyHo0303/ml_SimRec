"""Recompute the published metrics on CPU directly from either release ZIP."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from full_ranking import METRICS, embeddings, rank_all, user_sets
from run import ROOT, DATASETS, MODELS, BaseReader, CourseRunner, Data, config


def release_rows(archive):
    """Accept exactly one of the two published sets, independent of the ZIP name."""
    with (ROOT / 'report/扩展结果.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        record = ROOT / 'records/full' / row['dataset'] / row['seed'] / (row['model'] + '.json')
        row['record'] = json.loads(record.read_text(encoding='utf-8'))
    small = [r for r in rows if r['model'] == 'Mix' and r['seed'] == '2024']
    for subset in (small, rows):
        if sorted(archive.namelist()) == sorted(r['record']['checkpoint'] for r in subset):
            return subset
    raise ValueError('Expected the complete Mix-2024 or all-36 release ZIP.')


def check(row, prefix, actual):
    for metric, value in actual.items():
        expected = float(row[prefix + metric])
        if not np.isclose(value, expected, atol=5e-4, rtol=0):
            raise ValueError(f"{row['dataset']} {row['model']} {row['seed']} "
                             f"{prefix}{metric}: got {value}, expected {expected}")


@torch.inference_mode()
def replay(archive, data_dir, full):
    rows = release_rows(archive)
    for dataset in DATASETS:
        selected = [row for row in rows if row['dataset'] == dataset]
        hashes = {part: hashlib.sha256((data_dir / dataset / (part + '.csv')).read_bytes()).hexdigest()
                  for part in ('train', 'dev', 'test')}
        if any(r['record']['sha256'] != hashes for r in selected):
            raise ValueError(f'Data split or ID mapping mismatch: {dataset}')
        cfg = config('BPRMF', dataset, ROOT, 'cpu', 2024)
        cfg.path = str(data_dir)
        corpus = BaseReader(cfg)
        data = Data(corpus, 'cpu')
        if full:
            sets = user_sets(corpus)
        for row in selected:
            rec = row['record']
            raw = archive.read(rec['checkpoint'])
            if hashlib.sha256(raw).hexdigest() != rec['checkpoint_sha256']:
                raise ValueError(f"Checkpoint hash mismatch: {rec['checkpoint']}")
            name = row['model']
            base = name if name in MODELS else 'SimRec'
            args = config(base, dataset, ROOT, 'cpu', int(row['seed']))
            args.train, args.teacher_path = 0, ''
            model = MODELS[base](args, corpus).eval()
            state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            sampled = CourseRunner(args, data).measure(model, 'test')
            check(row, 'sample_', sampled)
            label = f"{dataset} {row['seed']} {name}  sampled NDCG@10={sampled['NDCG@10']:.5f}"
            if full:
                ranked = rank_all(*embeddings(model), *sets, 256)
                scores = {k: ranked[k].mean() for k in METRICS}
                check(row, 'full_', scores)
                label += f"  full NDCG@20={scores['NDCG@20']:.5f}"
            print(label, flush=True)
    print(f'Checked {len(rows)} checkpoints against the report.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'ReChorus/data')
    parser.add_argument('--full', action='store_true', help='Also check full-catalog ranking.')
    opts = parser.parse_args()
    torch.set_num_threads(4)
    with ZipFile(opts.zip) as archive:
        replay(archive, opts.data_dir, opts.full)
