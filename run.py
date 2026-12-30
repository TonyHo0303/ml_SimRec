"""ReChorus experiments. For training use launch.sh, for CPU checks run --preflight."""
import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'ReChorus' / 'src'
sys.path.insert(0, str(SRC))
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from models.general.BPRMF import BPRMF
from models.general.LightGCN import LightGCN
from models.general.SimRecTeacher import SimRecTeacher
from models.general.SimRec import SimRec
from utils import utils

DATASETS = ('Grocery_and_Gourmet_Food', 'MovieLens_1M')
MODELS = {'BPRMF': BPRMF, 'LightGCN': LightGCN, 'SimRecTeacher': SimRecTeacher,
          'SimRec': SimRec, 'Fixed': SimRec}
SCALES = [1., .75, 1.25, .5, 1.5, 0.]


def config(name, dataset, folder, device, seed):
    parser = argparse.ArgumentParser()
    BaseReader.parse_data_args(parser)
    BaseRunner.parse_runner_args(parser)
    MODELS[name].parse_model_args(parser)
    parser.set_defaults(dataset=dataset, path=str(SRC.parent / 'data'), device=device,
                        train=1, log_file=str(folder / (name + '.log')), buffer=0, num_workers=0,
                        model_path=str(folder / (name + '.pt')), random_seed=seed,
                        emb_size=32, batch_size=4096, eval_batch_size=4096, epoch=100, early_stop=10,
                        topk="5,10,20", main_metric='NDCG@10', lr=.001,
                        l2=1e-6 if name in ('BPRMF', 'LightGCN') else 0., n_layers=2,
                        teacher_path=str(folder / 'teacher_features.pt'), adaptive=int(name != 'Fixed'))
    return parser.parse_args([])


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False) + '\n')
    tmp.replace(path)


class Data:
    """Columnar GPU view of BaseReader. Row 0 in every candidate list is the positive."""
    def __init__(self, corpus, device):
        self.train = torch.as_tensor(corpus.data_df['train'][['user_id', 'item_id']].to_numpy(),
                                     dtype=torch.long, device=device).contiguous()
        self.clicked = torch.zeros((corpus.n_users, corpus.n_items), device=device, dtype=torch.bool)
        self.clicked[self.train[:, 0], self.train[:, 1]] = True
        if self.clicked.sum(1).max().item() >= corpus.n_items - 1:
            raise ValueError('Training user has no possible negative')
        self.evaluation = {}
        for phase in ('dev', 'test'):
            frame = corpus.data_df[phase]
            items = np.column_stack([frame.item_id, np.asarray(frame.neg_items.to_list())])
            if items.shape[1] != 100 or items.min() < 1 or items.max() >= corpus.n_items:
                raise ValueError('Unexpected candidate shape or ID range')
            self.evaluation[phase] = (torch.as_tensor(frame.user_id.to_numpy(), device=device),
                                      torch.as_tensor(items, device=device))

    def sample(self, rng):
        # Same uniform rejection distribution as GeneralModel.Dataset.actions_before_epoch.
        users = self.train[:, 0]
        random_ids = lambda n: torch.randint(1, self.clicked.shape[1], (n,),
                                             device=users.device, generator=rng)
        neg = random_ids(len(users))
        bad = torch.where(self.clicked[users, neg])[0]
        while bad.numel():
            neg[bad] = random_ids(len(bad))
            bad = bad[self.clicked[users[bad], neg[bad]]]
        return neg


class CourseRunner(BaseRunner):
    """Use the framework optimizer, models, losses and evaluation, with vectorized batches."""
    def __init__(self, args, data):
        super().__init__(args)
        self.data = data
        self.shuffle_rng = torch.Generator(device=args.device).manual_seed(args.random_seed + 1)
        self.neg_rng = torch.Generator(device=args.device).manual_seed(args.random_seed + 2)

    def fit(self, model, epoch=-1):
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        model.train()
        pairs = self.data.train
        order = torch.randperm(len(pairs), device=pairs.device, generator=self.shuffle_rng)
        neg = None if isinstance(model, SimRec) else self.data.sample(self.neg_rng)
        losses = []
        for idx in order.split(self.batch_size):
            users, pos = pairs[idx].T
            items = pos[:, None] if neg is None else torch.stack([pos, neg[idx]], dim=1)
            feed = dict(user_id=users, item_id=items, positive_id=pos, phase='train', batch_size=len(idx))
            model.optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(feed))
            loss.backward()
            model.optimizer.step()
            losses.append(loss.detach() * len(idx))
        value = torch.stack(losses).sum().item() / len(order)
        if not np.isfinite(value):
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
        return value

    @torch.no_grad()
    def scores(self, model, phase, alpha=1.):
        model.eval()
        users, candidates = self.data.evaluation[phase]
        if alpha != 1.:
            assert isinstance(model, SimRec)
            u, i = model.encode()
            u = model.users + alpha * (u - model.users)
            i = model.items + alpha * (i - model.items)
            scores = (u[users, None] * i[candidates]).sum(-1)
        else:
            # All evaluation rows fit in memory, graph propagation happens only once.
            feed = dict(user_id=users, item_id=candidates, phase=phase, batch_size=len(users))
            scores = model(feed)['prediction']
        values = scores.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite prediction')
        return values

    def measure(self, model, phase, alpha=1., output=None):
        scores = self.scores(model, phase, alpha)
        if output is not None:
            users, items = self.data.evaluation[phase]
            rank = (scores >= scores[:, :1]).sum(1)
            np.savez_compressed(output, rank=rank, user=users.cpu().numpy(), item=items[:, 0].cpu().numpy())
        return self.evaluate_method(scores, self.topk, self.metrics)

    def train(self, model, folder, name):
        history = []
        best, best_epoch = -1., 0
        started = perf_counter()
        with (folder / (name + '.jsonl')).open('w') as log:
            for epoch in range(1, self.epoch + 1):
                loss = self.fit(model, epoch)
                metrics = self.measure(model, 'dev')
                score = metrics[self.main_metric]
                if score > best:
                    best, best_epoch = score, epoch
                    model.save_model()
                row = dict(epoch=epoch, loss=loss, elapsed_s=perf_counter() - started, dev=metrics)
                history.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(f'{folder.parent.name} {folder.name} {name} epoch={epoch} loss={loss:.5f} '
                      f'dev NDCG@10={score:.6f} best={best_epoch} elapsed={row["elapsed_s"]:.2f}s',
                      flush=True)
                if epoch - best_epoch >= self.early_stop:
                    break
        model.load_state_dict(torch.load(model.model_path, map_location=model.device, weights_only=True))
        if isinstance(model, SimRecTeacher):
            model.export(folder / 'teacher_features.pt')
        record = dict(best_epoch=best_epoch, epochs=len(history), seconds=history[-1]['elapsed_s'],
                      params=model.count_variables(), dev=history[best_epoch - 1]['dev'])
        if name == 'SimRec':
            sweep = [(a, self.measure(model, 'dev', a)) for a in SCALES]
            alpha, val = max(sweep, key=lambda pair: pair[1][self.main_metric])
            record['calibration'] = dict(alpha=alpha, dev=val, sweep=sweep)
        record['test'] = self.measure(model, 'test', output=folder / (name + '.npz'))
        if name == 'SimRec':
            record['calibration']['test'] = self.measure(model, 'test', alpha, folder / 'Calibrated.npz')
        return record


def verify_gpu():
    if not os.getenv('TMUX') or not os.getenv('SIMREC_SESSION') or not torch.cuda.is_available():
        raise RuntimeError('GPU training requires launch.sh in a detached tmux session with CUDA')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected a single visible GPU')
    if os.environ.get("SIMREC_SHARED") == "1":
        free, total = torch.cuda.mem_get_info()
        if free < 12 * 2**30:
            raise RuntimeError("Insufficient remaining memory on the requested GPU")
        torch.cuda.set_per_process_memory_fraction(8 * 2**30 / total, device=0)
    torch.empty(1, device='cuda')
    visible = os.environ['CUDA_VISIBLE_DEVICES']
    pid = str(os.getpid())
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                   '--format=csv,noheader,nounits'], text=True)
    mine = [line for line in apps.splitlines() if [x.strip() for x in line.split(',')][:2] == [visible, pid]]
    if not mine:
        raise RuntimeError(f'No process {pid} on {visible}')
    others = [line for line in apps.splitlines() if line.split(',')[0].strip() == visible and line not in mine]
    if others and os.environ.get('SIMREC_SHARED') != '1':
        # Race between selecting a device and allocating a CUDA context. Release and try later.
        print('GPU now occupied, returning to the queue', flush=True)
        os.execv(sys.executable, [sys.executable, '-u', str(ROOT / 'gpu_guard.py'),
                                  *sys.argv[1:]])
    owner = subprocess.check_output(['ps', '-o', 'user:32=', '-p', pid], text=True).strip()
    info = dict(gpu=os.environ['SIMREC_GPU'], uuid=visible, device=torch.cuda.get_device_name(0),
                pid=pid, owner=owner, session=os.environ['SIMREC_SESSION'], process=mine[0],
                python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                pandas=pd.__version__, cuda=torch.version.cuda)
    print('GPU_VERIFIED', json.dumps(info), flush=True)
    return info


def preflight(folder, corpus, data, dataset):
    # One forward/backward check per model. No optimization, no test scores.
    for name, cls in MODELS.items():
        args = config(name, dataset, folder, torch.device('cpu'), 2024)
        args.top_range = 32
        utils.init_seed(2024)
        model = cls(args, corpus)
        runner = CourseRunner(args, data)
        if name == 'BPRMF':
            neg = data.sample(runner.neg_rng)
            assert not data.clicked[data.train[:, 0], neg].any()
        users, pos = data.train[:32].T
        feed = dict(user_id=users, item_id=torch.stack([pos, neg[:32]], 1), positive_id=pos,
                    batch_size=len(pos), phase='train')
        loss = model.loss(model(feed))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if name == 'SimRecTeacher':
            model.export(folder / 'teacher_features.pt')
        # Cross-check the vectorized view against ReChorus' own Dataset.
        model.eval()
        ds = cls.Dataset(model, corpus, 'dev')
        mini = ds.collate_batch([ds[k] for k in range(8)])
        u, c = data.evaluation['dev']
        assert torch.equal(mini['user_id'], u[:8]) and torch.equal(mini['item_id'], c[:8])
        with torch.no_grad():
            torch.testing.assert_close(model(mini)['prediction'],
                model(dict(user_id=u[:8], item_id=c[:8], batch_size=8))['prediction'])
        print(f'CPU preflight OK {dataset} {name} params={model.count_variables()}', flush=True)


def execute(job):
    device = torch.device('cpu' if job.preflight else 'cuda')
    if job.preflight:
        torch.set_num_threads(4)
    else:
        info = verify_gpu()
        job.out.mkdir(parents=True, exist_ok=True)
        save_json(job.out / f"device_{info['gpu']}.json", info)
    for dataset in job.datasets:
        cfg = config('BPRMF', dataset, job.out, device, job.seeds[0])
        corpus = BaseReader(cfg)
        data = Data(corpus, device)
        if job.preflight:
            with tempfile.TemporaryDirectory() as tmp:
                preflight(Path(tmp), corpus, data, dataset)
            continue
        checksums = {k: hashlib.sha256((Path(cfg.path) / dataset / f'{k}.csv').read_bytes()).hexdigest()
                     for k in ('train', 'dev', 'test')}
        for seed in job.seeds:
            folder = job.out / dataset / str(seed)
            folder.mkdir(exist_ok=True, parents=True)
            for name, cls in MODELS.items():
                result = folder / (name + '.json')
                args = config(name, dataset, folder, device, seed)
                settings = json.loads(json.dumps(vars(args), default=str))
                if result.exists():
                    previous = json.loads(result.read_text())
                    if previous['config'] != settings or previous['sha256'] != checksums:
                        raise RuntimeError(f'Changed inputs, choose a new --out for {result}')
                    print('Skipping completed run', result)
                    continue
                utils.init_seed(seed)
                model = cls(args, corpus).to(device)
                runner = CourseRunner(args, data)
                torch.cuda.reset_peak_memory_stats()
                record = runner.train(model, folder, name)
                record.update(model=name, dataset=dataset, seed=seed, device=info, config=settings,
                              sha256=checksums, peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
                save_json(result, record)
                print('FINISHED', dataset, seed, name, record['test'], flush=True)
                del model, runner
                gc.collect()
                torch.cuda.empty_cache()
        del corpus, data
    print('PREFLIGHT_COMPLETE' if job.preflight else 'TRAINING_COMPLETE', flush=True)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    cli = argparse.ArgumentParser()
    cli.add_argument('--preflight', action='store_true')
    cli.add_argument('--seeds', type=int, nargs='+', default=[2024])
    cli.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    cli.add_argument('--out', type=Path, default=ROOT / 'experiments' / 'main')
    execute(cli.parse_args())
