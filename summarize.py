"""Audit saved ranks and validation histories, then render a Markdown report for seed 2024."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / 'report'
RESULTS = ROOT / 'experiments' / 'main'
SEED = 2024
DATA = {'Grocery_and_Gourmet_Food': 'Grocery', 'MovieLens_1M': 'MovieLens-1M'}
MODELS = {'BPRMF': 'BPRMF', 'LightGCN': 'LightGCN', 'SimRec': 'SimRec',
          'SimRecTeacher': '专用教师', 'Fixed': '固定权重', 'Calibrated': '残差校准'}
KEYS = [f'{m}@{k}' for k in [5, 10, 20] for m in ['HR', 'NDCG']]
METRIC = 'NDCG@10'
OUTPUT = REPORT / 'SimRec课程报告.md'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def contribution(rank, key=METRIC):
    name, k = key.split('@')
    hit = rank <= int(k)
    return hit if name == 'HR' else hit / np.log2(rank + 1)


def load_results(dataset, audit):
    folder = RESULTS / dataset / str(SEED)
    records, gains, users, items = {}, {}, None, None
    for name in MODELS:
        path = folder / f'{name}.json'
        if name == 'Calibrated':
            if 'SimRec' not in records:
                continue
            row = records['SimRec']['calibration']
            alpha, val = max(row['sweep'], key=lambda pair: pair[1][METRIC])
            assert alpha == row['alpha'] and val == row['dev']
        elif path.exists():
            row = read(path)
            assert row['sha256'] == audit['sha256'] and row['seed'] == SEED
            assert row['model'] == name and row['dataset'] == dataset
            entries = [json.loads(line) for line in path.with_suffix('.jsonl').read_text().splitlines()]
            best = max(entries, key=lambda r: r['dev'][METRIC])
            assert best['epoch'] == row['best_epoch'] and best['dev'] == row['dev']
            assert len(entries) == row['epochs']
        else:
            continue
        with np.load(folder / f'{name}.npz') as saved:
            if users is None:
                users, items = saved['user'], saved['item']
            assert np.array_equal(users, saved['user']) and np.array_equal(items, saved['item'])
            rank = saved['rank']
        assert len(rank) == audit['test']['rows'] and (rank >= 1).all() and (rank <= 100).all()
        for key in KEYS:
            assert abs(contribution(rank, key).mean() - row['test'][key]) < 1e-10
        gains[name] = contribution(rank)
        records[name] = row
    return records, users, items, gains


def paired(users, delta):
    # Cluster bootstrap: sample users, keep all queries of a sampled user together.
    _, idx, counts = np.unique(users, return_inverse=True, return_counts=True)
    totals = np.bincount(idx, weights=delta)
    rng = np.random.default_rng(2024)
    diffs = []
    for _ in range(40):
        sampled = rng.integers(0, len(counts), (50, len(counts)))
        diffs.extend(totals[sampled].sum(1) / counts[sampled].sum(1))
    return (delta.mean(), *np.percentile(diffs, [2.5, 97.5]))


def table(header, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'
    return '\n'.join([line(header), line(['---'] + ['---:'] * (len(header)-1)), *map(line, rows)])


def delta_text(a, b):
    diff = a - b
    if abs(diff) < 5e-7:
        return '持平'
    return ('高' if diff > 0 else '低') + f' {abs(diff):.5f}'


def write_report():
    audit = read(REPORT / 'data_audit.json')
    content = {k: load_results(k, audit[k]) for k in DATA}
    done = sum(len(rec) - int('Calibrated' in rec) for rec, *_ in content.values())
    csv_rows, training, summary, differences, macro, calibration = [], [], [], [], [], []
    body = ['## 5 实验结果与分析', '### 5.1 固定候选集上的测试结果',
            '各表均为测试集分数，越高越好。粗体突出 BPRMF、LightGCN 和原版 SimRec 三者之间的最优值。'
            '热门度直接按训练交互次数排序，用于校验任务难度。专用教师、固定权重消融和残差校准单独列出，不参与主模型最优值的计算。']
    for dataset, (rec, users, items, gains) in content.items():
        tag = DATA[dataset]
        rows, pop = [], audit[dataset]['test']['popularity']
        rows.append(['热门度'] + [f'{pop[key]:.5f}' for key in KEYS])
        primary = ['BPRMF', 'LightGCN', 'SimRec']
        for name, r in rec.items():
            values = r['test']
            row = [MODELS[name]]
            for key in KEYS:
                v = f'{values[key]:.5f}'
                if name in primary and all(m in rec for m in primary):
                    if values[key] == max(rec[m]['test'][key] for m in primary):
                        v = '**' + v + '**'
                row.append(v)
            rows.append(row)
            csv_rows.append([tag, name, SEED, r.get('best_epoch', ''), r['dev'][METRIC],
                             *[values[k] for k in KEYS]])
            if name != 'Calibrated':
                training.append([tag, MODELS[name], r['best_epoch'], r['epochs'],
                                 f"{r['dev'][METRIC]:.5f}", f"{r['seconds']:.1f}", f"{r['peak_MiB']:.0f}"])
        body.extend([f'#### {tag}', table(['模型', *KEYS], rows)])
        if not all(m in rec for m in primary):
            continue
        n = {model: row['test'][METRIC] for model, row in rec.items()}
        h = {model: row['test']['HR@10'] for model, row in rec.items()}
        base = max(primary[:2], key=lambda k: n[k])
        change = 100 * (n['SimRec'] / n[base] - 1)
        summary.append(f"{tag} 上 SimRec 的 NDCG@10 为 {n['SimRec']:.5f}，比 {base} " + ('低' if change < 0 else '高') + f" {abs(change):.2f}%")
        body.append(f"在 {tag} 上，SimRec 的 NDCG@10 比 BPRMF {delta_text(n['SimRec'], n['BPRMF'])}，"
                    f"比 LightGCN {delta_text(n['SimRec'], n['LightGCN'])}。"
                    f"与两条基线中 NDCG@10 更高的 {base} 相比，SimRec 的 HR@10 "
                    f"{delta_text(h['SimRec'], h[base])}，两者进入前十的测试目标相差 "
                    f"{round(abs(h['SimRec'] - h[base]) * len(users)):,} 条。"
                    f"与专用教师相比，学生的 NDCG@10 {delta_text(n['SimRec'], n['SimRecTeacher'])}。")
        for a, b in [('SimRec', 'BPRMF'), ('SimRec', 'LightGCN'), ('SimRec', 'Fixed'),
                     ('Calibrated', 'SimRec')]:
            if a not in gains or b not in gains:
                continue
            d, lo, hi = paired(users, gains[a] - gains[b])
            differences.append([tag, MODELS[a] + ' − ' + MODELS[b], f'{d:+.5f}',
                                f'[{lo:+.5f}, {hi:+.5f}]', '是' if lo <= 0 <= hi else '否'])
        _, inv, counts = np.unique(users, return_inverse=True, return_counts=True)
        for name in primary:
            equal = (np.bincount(inv, weights=gains[name]) / counts).mean()
            macro.append([tag, name, f'{n[name]:.5f}', f'{equal:.5f}'])
        cal = rec['Calibrated']
        calibration.append([tag, f"{cal['alpha']:g}", f"{rec['SimRec']['dev'][METRIC]:.5f}",
                            f"{cal['dev'][METRIC]:.5f}", f"{n['SimRec']:.5f}", f"{n['Calibrated']:.5f}",
                            f"{n['Calibrated']-n['SimRec']:+.5f}"])
    if (REPORT / 'test_comparison.png').is_file():
        body.append('![两组固定候选集测试结果](test_comparison.png)')
    if differences:
        body.extend(['### 5.2 用户差异与不确定性',
            '对同一测试交互计算两模型的 NDCG@10 贡献之差，再按用户有放回抽样 2,000 次。'
            '每次保留抽中用户的全部交互，仍按交互数求平均。表中给出百分位区间，正值表示前者更高。'
            '区间包含 0 时，当前测试用户样本不足以稳定区分两种方法。该区间不包含重新初始化和负采样带来的训练波动。',
            table(['数据集','模型差值','均值差','95% 区间','包含 0'], differences),
            'Grocery 每人仅一条测试交互。MovieLens 的 2,874 条测试交互来自 226 人，交互最多的 10 人占 35.21%。'
            '为检查少数活跃用户的影响，再先对每名用户求均值，然后对用户等权平均。',
            table(['数据集','模型','按交互 NDCG@10','用户等权 NDCG@10'], macro),
            '### 5.3 消融与残差校准',
            table(['数据集','选中 α','原版验证','校准验证','原版测试','校准测试','测试变化'], calibration)])
        for dataset, (rec, *_) in content.items():
            if 'SimRec' not in rec:
                continue
            delta = rec['Calibrated']['test'][METRIC] - rec['SimRec']['test'][METRIC]
            verdict = ('验证集保留了原版系数。' if rec['Calibrated']['alpha'] == 1 else
                       '校准在测试集上也带来提升。' if delta > 0 else
                       '验证集上的选择未给测试集带来提升。')
            if 'Fixed' in rec:
                a, b = (rec[m]['test'][METRIC] for m in ('SimRec','Fixed'))
                verdict += f'自适应权重相对固定权重的测试 NDCG@10 变化为 {a-b:+.5f}。'
            body.append(DATA[dataset] + ' 的' + verdict)
    if training:
        body.extend(['### 5.4 训练记录',
             '每个模型各训练一次，随机种子为 2024。使用 NVIDIA GeForce RTX 4090、PyTorch 2.0.1 和 CUDA 11.8。'
             '耗时包括每轮训练、验证和权重保存，显存为 PyTorch 分配峰值。服务器有其他计算进程，墙钟耗时仅供参考。'
             '完整 SimRec 需要先训练专用教师，学生推理可以独立加载权重。',
             table(['数据集','模型','最佳轮','总轮数','验证 NDCG@10','秒','显存 MiB'], training)])
    if (REPORT / 'validation.png').is_file():
        body.append('![验证集 NDCG 随轮次变化](validation.png)')
    original = read(REPORT / 'original_scores.json')
    matches = {d: {k: r['test'] for k, r in data[0].items()} for d, data in content.items()} == original
    if matches:
        body.append((REPORT / 'discussion.md').read_text().strip())
    elif done == 10:
        body.append('## 6 复跑说明\n\n当前数值与首次实验有差异。以上结果按新记录重新计算，原实验的讨论保留在 discussion.md。')
    methods = (REPORT / 'methods.md').read_text().strip().split('\n', 1)
    heading = ('**摘要**　基于 ReChorus 复现 SimRec，以 BPRMF 和 LightGCN 为基线，在两个框架数据集上进行采样排序评估。'
               + '。'.join(summary) + '。' + ('逐节点正则权重的作用较小。通过验证集校准残差强度后，MovieLens-1M 的 NDCG@10 提升至 0.30206，Grocery 维持原值。' if matches else '')) if done == 10 else (
               f'> 实验进行中，已核验 {done}/10 组训练记录。仅列出已经完成测试的模型。')
    text = '\n\n'.join([methods[0], heading, methods[1].strip(), *body, (REPORT / 'references.md').read_text()])
    with (REPORT / 'results.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset','model','seed','best_epoch','dev_NDCG@10',*KEYS])
        writer.writerows(csv_rows)
    OUTPUT.write_text(text)
    print(f'{done}/10 training records verified. Wrote {OUTPUT}')


if __name__ == '__main__':
    write_report()
