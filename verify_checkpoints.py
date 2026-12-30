"""Replay test ranking from the saved checkpoints on CPU, without teachers for students."""
from run import BaseReader, CourseRunner, Data, MODELS, DATASETS, ROOT, config
import json
import torch
import numpy as np

torch.set_num_threads(4)
for dataset in DATASETS:
    folder = ROOT / 'experiments' / 'main' / dataset / '2024'
    corpus = BaseReader(config('BPRMF', dataset, folder, 'cpu', 2024))
    data = Data(corpus, 'cpu')
    for name, cls in MODELS.items():
        args = config(name, dataset, folder, 'cpu', 2024)
        args.train, args.teacher_path = 0, ''
        model = cls(args, corpus)
        model.load_state_dict(torch.load(args.model_path, map_location='cpu', weights_only=True))
        runner = CourseRunner(args, data)
        row = json.loads((folder / f'{name}.json').read_text())
        for label, scale in ([(name, 1.), ('Calibrated', row['calibration']['alpha'])]
                             if name == 'SimRec' else [(name, 1.)]):
            scores = runner.scores(model, 'test', scale)
            ranks = (scores >= scores[:, :1]).sum(1)
            with np.load(folder / f'{label}.npz') as saved:
                exact = (ranks == saved['rank']).mean()
            target = row['test'] if label == name else row['calibration']['test']
            replay = runner.evaluate_method(scores, runner.topk, runner.metrics)
            err = max(abs(v-target[k]) for k,v in replay.items())
            print(dataset, label, f'rank agreement {exact:.7f}, max metric error {err:.8g}', flush=True)
            if exact < .999 or err > 0.0005:
                raise AssertionError('Unexpected CPU and GPU disagreement')
