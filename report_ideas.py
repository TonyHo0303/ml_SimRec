"""Collect the audited extension results. Run from simrec_course after eval_ideas.py."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from run_ideas import ROOT, OUT, BASE, SEEDS, SELECTION, TRIALS, DATASETS, KEY, read
from summarize import paired, table, contribution

REPORT = ROOT/'report'
FULL = ROOT/'experiments/full'
LABELS = dict(zip(DATASETS,['Grocery','MovieLens-1M']))
SK = ('HR@5','NDCG@5','HR@10','NDCG@10','HR@20','NDCG@20')
FK = ('Recall@10','NDCG@10','Recall@20','NDCG@20')
ORIGINAL = ('BPRMF','LightGCN','SimRecTeacher','Fixed','SimRec')


def f(x):
    return f'{x:.5f}'


def metric_path(ds,seed,name,full):
    if full:
        base = FULL
    elif name in ORIGINAL and name!='SimRec':
        base = BASE
    else:
        base = OUT/'sampled'
    return base/ds/str(seed)/(name+'.json')


def load(ds,seed,name):
    folder = (BASE if seed == 2024 and name in ORIGINAL else OUT)/ds/str(seed)
    path = folder/(name+'.json')
    record = read(path)
    history = [json.loads(row) for row in path.with_suffix('.jsonl').read_text().splitlines()]
    best = max(history,key=lambda x:x['dev'][KEY])
    assert best['epoch']==record['best_epoch'] and best['dev']==record['dev']
    assert record['epochs']==len(history)
    result = dict(dataset=ds, model=name, seed=seed, best_epoch=record['best_epoch'],
                  epochs=record['epochs'], seconds=record['seconds'], dev=record['dev'][KEY],
                  hard_fraction=float(np.mean([r.get('hard_fraction',0) for r in history[1:]])))
    files = [metric_path(ds,seed,name,m) for m in (False,True)]
    for kind,keys,p in zip(('sample','full'),(SK,FK),files):
        data = read(p)
        assert data['sha256']==record['sha256']
        assert data['model']==name and data['seed']==seed and data['dataset']==ds
        if 'checkpoint_sha256' in data:
            assert hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()==data['checkpoint_sha256']
        with np.load(p.with_suffix('.npz')) as ranks:
            for k in keys:
                x = ranks[k] if kind=='full' else contribution(ranks['rank'],k)
                assert abs(x.mean()-data['test'][k]) < 1e-10
                result[kind+'_'+k]=data['test'][k]
        cal = data.get('calibration') or record.get('calibration')
        if kind=='sample' and cal:
            assert cal['alpha']==max(cal['sweep'],key=lambda r:r[1][KEY])[0]
            result.update(alpha=cal['alpha'], calibrated=cal['test'][KEY])
    return result


def interval(ds,winner,full,ref='SimRec'):
    # Each bootstrap draw resamples users, holding these three fitted pairs fixed.
    deltas = []
    users = None
    for seed in SEEDS:
        outcomes = []
        for name in [ref,winner]:
            with np.load(metric_path(ds,seed,name,full).with_suffix('.npz')) as a:
                if users is None:
                    users = a['user']
                    align = a['n_pos' if full else 'item']
                assert np.array_equal(users,a['user'])
                assert np.array_equal(align,a['n_pos' if full else 'item'])
                outcomes.append(a['NDCG@20'] if full else contribution(a['rank']))
        deltas.append(outcomes[1]-outcomes[0])
    return paired(users,np.mean(deltas,axis=0))


def build():
    sel = read(SELECTION)
    winner = sel['winner']
    result = {}
    all_rows = []
    for ds in DATASETS:
        for s in SEEDS:
            for n in ((*ORIGINAL,*TRIALS,'Switch') if s==2024 else ('SimRec',winner,'Switch')):
                row = load(ds,s,n)
                result[ds,s,n] = row
                all_rows.append(row)
                if s==2024 and n in sel['values']:
                    assert sel['values'][n][ds]==row['dev']
    with (REPORT/'扩展结果.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        fields = list(dict.fromkeys(k for r in all_rows for k in r))
        writer = csv.DictWriter(fp,fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    def series(ds,n,key):
        return np.asarray([result[ds,s,n][key] for s in SEEDS])
    screen = []
    for n in ('SimRec',*sorted(TRIALS,key=sel['gains'].get,reverse=True),'Switch'):
        row = [n]
        for ds in DATASETS:
            r = result[ds,2024,n]
            row.extend([f(r['dev']),f"{r['best_epoch']} / {r['epochs']}"])
        row.append(f"{100*sel['gains'][n]:+.2f}%" if n in TRIALS else '参照' if n=='SimRec' else '消融')
        screen.append(row)
    parts = ['## 5 实验结果与分析','### 5.1 先按验证集筛选',
        '训练使用两张共享的 RTX 4090，两个数据集各用一个训练进程。每个方案都从随机学生开始更新参数。验证 NDCG@10 越高越好，轮次列为最佳轮与实际训练轮数，最后一列对两组相对变化等权平均。',
        table(['方案','Grocery 验证','最佳 / 实跑','MovieLens 验证','最佳 / 实跑','平均相对变化'],screen),
        f"六组候选中选中 **{winner}**，验证平均相对变化为 {sel['gains'][winner]:+.2%}。初筛只用种子 2024。为了避免挑选测试结果，额外对照及全库成绩均不用于重新指定胜出方案。",
        '![六种改进相对原版的验证 NDCG 变化](screen.png)',
        '### 5.2 测试集上的两种排名任务',
        '采样评测按交互计算，每条交互含 100 个候选。全库评测按用户计算，保留每名用户全部测试正例，同时屏蔽编号 0 和训练、验证中出现过的物品，各用户等权。全库 Recall@K 等于命中数除以该用户的测试正例数，NDCG@K 用最多 K 个正例构成的理想排序归一化。物品同分按编号升序。两种协议都使用采样验证集选出的同一检查点，不能直接比较分值大小。',
        '以下各行都使用种子 2024。前两列为采样指标，后两列为全库指标。粗体标出按验证集入选的模型。']
    for ds,tag in LABELS.items():
        rows = []
        for name in ('BPRMF','LightGCN','SimRecTeacher','SimRec','Fixed',*TRIALS,'Switch'):
            r = result[ds,2024,name]
            row = [name,*[f(r[k]) for k in ['sample_HR@10','sample_NDCG@10','full_Recall@20','full_NDCG@20']]]
            rows.append(['**'+c+'**' for c in row] if name==winner else row)
        parts += ['#### '+tag,table(['模型','采样 HR@10','采样 NDCG@10','全库 Recall@20','全库 NDCG@20'],rows)]
    parts += ['### 5.3 多种子成对复核',
        '每对原版和改进版用相同学生种子、相同的冻结教师与数据划分。下表的标准差是三个种子间的样本标准差。种子 2024 参与了方案筛选，后两次重训提供额外的稳定性检查。']
    runs, aggregate, summary = [],[],[]
    for ds,tag in LABELS.items():
        summary.append(tag)
        for label,key in [('采样 @10','sample_NDCG@10'),('全库 @20','full_NDCG@20')]:
            baseline, proposed = (series(ds,n,key) for n in ['SimRec',winner])
            differences = proposed-baseline
            d,lo,hi = interval(ds,winner,key.startswith('full'))
            assert abs(d - differences.mean()) < 1e-10
            runs.append([tag,label,*[f'{v:+.5f}' for v in differences],f'[{lo:+.5f}, {hi:+.5f}]'])
            change = proposed.mean()/baseline.mean()-1
            aggregate.append([tag,label,*[f'{v.mean():.5f} ± {v.std(ddof=1):.5f}' for v in (baseline,proposed)],
                              f'{change:+.2%}'])
            summary.append(f'{label} {change:+.2%}')
    for ds,tag in LABELS.items():
        for name in ('SimRec',winner):
            print(tag,name,'sample NDCG@10',series(ds,name,'sample_NDCG@10'),'full NDCG@20',series(ds,name,'full_NDCG@20'))
    parts.extend([table(['数据集','NDCG','原版 SimRec',winner,'均值相对变化'],aggregate),
                  '下表列出各次 NDCG 差值（改进版减原版）。先对同一查询的三次差值取平均，再按用户有放回抽样 2,000 次，计算百分位区间。采样协议保留用户内全部交互，全库协议每位用户一行。区间反映给定模型下的测试用户差异，未计入重新训练教师和筛选六个方案的不确定性。',
                  table(['数据集','NDCG','2024','2025','2026','配对差值 95% 区间'],runs),
                  '![跨三个种子的成对比较](replicate.png)',
                  '### 5.4 消融与补充诊断'])
    switch = []
    for ds,tag in LABELS.items():
        for label,key in [('采样 @10','sample_NDCG@10'),('全库 @20','full_NDCG@20')]:
            ms, ss = (series(ds,n,key) for n in [winner,'Switch'])
            d,lo,hi = interval(ds,winner,key.startswith('full'),'Switch')
            assert abs((ms-ss).mean()-d) < 1e-10
            switch.append([tag,label,f(ss.mean()),f(ms.mean()),f'{d:+.5f}',f'[{lo:+.5f}, {hi:+.5f}]'])
    parts += [f'**入选方案与教师替换的直接比较。** Switch 是看到初筛结果后追加的对照。两者都保持原专用教师的高阶嵌入，区别在于预测软标签对专用教师的依赖程度。表中指标是三个种子的测试 NDCG 均值，最后两列为 {winner} 减 Switch。',
              table(['数据集','NDCG','Switch','Mix','差值','配对差值 95% 区间'],switch),
              '**推理校准。** 取种子 2024 的已训练学生检查点，单独改变残差分支的幅度。']
    ablation = []
    for ds,tag in LABELS.items():
        for n in ['SimRec',winner]:
            r = result[ds,2024,n]
            ablation.append([tag,n,f(r['sample_NDCG@10']),f"{r['alpha']:g}",f(r['calibrated'])])
    parts.append(table(['数据集','模型','采样 NDCG@10','验证选定 α','校准后测试 NDCG@10'],ablation))
    for ds,tag in LABELS.items():
        rows = [result[ds,2024,n] for n in ('Boundary','Consensus')]
        parts.append(f"{tag} 中，预热后的实际困难对占比为 Boundary {rows[0]['hard_fraction']:.2%}、Consensus {rows[1]['hard_fraction']:.2%}。")
    print(' / '.join(summary))
    stats = dict(switch=switch,aggregate=aggregate,paired=runs,selected=winner)
    (REPORT/'三种子汇总.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
    (REPORT/'扩展结果.md').write_text('\n\n'.join(parts)+'\n')
    print('Checked',len(all_rows),'result rows')


if __name__=='__main__':
    build()
