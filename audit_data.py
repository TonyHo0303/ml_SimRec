"""Audit ReChorus Top-K files and score the fixed popularity reference on CPU."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ReChorus" / "src"))
from helpers.BaseRunner import BaseRunner

NAMES = {"Grocery_and_Gourmet_Food": "Grocery", "MovieLens_1M": "MovieLens"}
PHASES = {"train": "训练", "dev": "验证", "test": "测试"}
PAIR = ["user_id", "item_id"]
KS = [5, 10, 20]


def describe(frame):
    counts = frame.groupby("user_id").size()
    day = pd.to_datetime(frame.time, unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
    return dict(
        rows=len(frame), users=len(counts), items=frame.item_id.nunique(),
        duplicate_pairs=int(frame.duplicated(PAIR).sum()),
        start=str(day.min()), end=str(day.max()), sorted_by_time=frame.time.is_monotonic_increasing,
        rows_per_user=dict(mean=float(counts.mean()), median=float(counts.median()),
                           min=int(counts.min()), max=int(counts.max())),
        top10_user_rows=int(counts.nlargest(10).sum()),
    )


def boundary(earlier, later):
    delta = (later.groupby("user_id").time.min() - earlier.groupby("user_id").time.max()).dropna()
    return dict(shared_users=len(delta), reversed_users=int((delta < 0).sum()),
                tied_users=int((delta == 0).sum()),
                global_gap_seconds=int(later.time.min() - earlier.time.max()))


def candidates(frame, train, positives, frequencies):
    neg = np.asarray(frame.neg_items.map(json.loads).to_list(), dtype=np.int64)
    if neg.shape != (len(frame), 99) or neg.min() < 1 or neg.max() >= len(frequencies):
        raise ValueError("Expected 99 negative IDs per row in the item catalog")
    duplicated = np.diff(np.sort(neg, axis=1), axis=1) == 0
    conflicts = sum(not positives[uid].isdisjoint(row) for uid, row in zip(frame.user_id, neg))
    scores = frequencies[np.column_stack((frame.item_id, neg))]
    cold_pos = scores[:, 0] == 0
    cold_neg = scores[:, 1:] == 0
    # Keep the official duplicates and tie handling, with the target at index 0.
    metrics = BaseRunner.evaluate_method(scores, KS, ["HR", "NDCG"])
    ranks = (scores >= scores[:, :1]).sum(axis=1)
    ndcg10 = (ranks <= 10) / np.log2(ranks + 1)
    if not np.isclose(ndcg10.mean(), metrics["NDCG@10"]):
        raise AssertionError("NDCG definition differs from BaseRunner")
    return dict(
        unseen_user_rows=int((~frame.user_id.isin(train.user_id)).sum()),
        cold_target_items=frame.item_id[cold_pos].nunique(), cold_target_rows=int(cold_pos.sum()),
        cold_negative_rows=int(cold_neg.any(axis=1).sum()), cold_negative_slots=int(cold_neg.sum()),
        negatives_per_row=neg.shape[1], distinct_negatives_per_row_mean=float(neg.shape[1] - duplicated.sum(1).mean()),
        duplicate_negative_rows=int(duplicated.any(axis=1).sum()),
        extra_duplicate_slots=int(duplicated.sum()), negative_conflict_rows=conflicts,
        popularity=metrics, popularity_tie_rows=int((scores[:, 1:] == scores[:, :1]).any(axis=1).sum()),
        popularity_macro_ndcg10=float(pd.Series(ndcg10, index=frame.index).groupby(frame.user_id).mean().mean()),
        popularity_cold_ndcg10=float(ndcg10[cold_pos].mean()) if cold_pos.any() else None,
        popularity_warm_ndcg10=float(ndcg10[~cold_pos].mean()) if (~cold_pos).any() else None,
    )


def audit(name):
    folder = ROOT / "ReChorus" / "data" / name
    paths = {phase: folder / f"{phase}.csv" for phase in PHASES}
    frames = {phase: pd.read_csv(path, sep="\t") for phase, path in paths.items()}
    train = frames["train"]
    full = pd.concat([f[PAIR + ["time"]] for f in frames.values()], ignore_index=True)
    if any(full[c].min() != 1 or full[c].max() != full[c].nunique() for c in PAIR):
        raise ValueError(f"{name} requires dense positive user and item IDs")
    positives = full.groupby("user_id").item_id.agg(set).to_dict()
    freq = np.bincount(train.item_id, minlength=full.item_id.max() + 1)
    result = dict(
        sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
        users=full.user_id.nunique(), items=full.item_id.nunique(), rows=len(full),
        duplicate_pairs=int(full.duplicated(PAIR).sum()), cold_items=int((freq[1:] == 0).sum()),
        train_density=len(train.drop_duplicates(PAIR)) / (full.user_id.nunique() * full.item_id.nunique()),
        boundaries={f"{a}_{b}": boundary(frames[a], frames[b])
                    for a, b in [("train", "dev"), ("dev", "test"), ("train", "test")]},
    )
    for phase, frame in frames.items():
        result[phase] = describe(frame)
        if phase != "train":
            result[phase].update(candidates(frame, train, positives, freq))
    return result


def markdown(results):
    g, m = results["Grocery_and_Gourmet_Food"], results["MovieLens_1M"]
    lines = [
        "# 数据核查与热门度参照",
        "",
        "逐行核对 ReChorus 的 Grocery_and_Gourmet_Food（Grocery）与 MovieLens_1M（MovieLens）三份划分。"
        "文件扩展名为 CSV，分隔符为制表符。所有统计保留文件原样。",
        "",
        "## 交互分布和时间边界",
        "",
        "| 数据集 | 划分 | 交互数 | 用户数 | 物品数 | 人均交互 | 中位数 | 起止日期（东八区） |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, d in results.items():
        for phase, label in PHASES.items():
            f = d[phase]
            lines.append(f"| {NAMES[name]} | {label} | {f['rows']:,} | {f['users']:,} | {f['items']:,} "
                         f"| {f['rows_per_user']['mean']:.2f} | {f['rows_per_user']['median']:g} "
                         f"| {f['start'][:10]} 至 {f['end'][:10]} |")
    lines.append("")
    for name, d in results.items():
        lines.append(f"- {NAMES[name]} 共 {d['users']:,} 名用户、{d['items']:,} 个物品、{d['rows']:,} 条交互。"
                     f"合并三份划分后，重复的用户与物品配对有 {d['duplicate_pairs']:,} 条。"
                     f"训练集覆盖全部可能配对的 {d['train_density']:.3%}。")
    lines += [
        "",
        "时间顺序按同一用户前一集合的最晚时刻与后一集合的最早时刻比较。Grocery 按用户保留末两次交互，"
        "不同用户的训练与测试日期可交叠。MovieLens 依全局自然日切分，过滤训练未见的用户和物品。",
        "",
        "| 数据集 | 边界 | 两侧均有交互的用户 | 时间倒序人数 | 时间相同人数 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, d in results.items():
        for pair, b in d["boundaries"].items():
            boundary_name = " → ".join(PHASES[x] for x in pair.split("_"))
            lines.append(f"| {NAMES[name]} | {boundary_name} | {b['shared_users']:,} "
                         f"| {b['reversed_users']:,} | {b['tied_users']:,} |")
    lines += [
        "",
        "Grocery 的时间戳按天记录，同日事件的真实先后无法由时间戳确定。"
        "MovieLens 的测试用户仅占训练用户的 "
        f"{m['test']['users'] / m['train']['users']:.2%}，其中测试交互最多的 10 人贡献 "
        f"{m['test']['top10_user_rows']:,} 条，占 {m['test']['top10_user_rows']/m['test']['rows']:.2%}。"
        "按交互取平均会让这部分用户影响更大。Grocery 每位用户恰好贡献一次测试交互，用户权重相同。"
        "两组分数适合在各自数据集内比较，不能将差异全部归因于训练数据稀疏程度。",
        "",
        "## 固定候选集",
        "",
        "每行含 1 个正例和 99 个负例。冲突指负例出现在该用户任一划分的正例中。"
        "冷物品指训练集未出现的物品。表内均按评测行计数。",
        "",
        "| 数据集 | 划分 | 训练未见用户 | 含重复负例 | 存在冲突 | 目标为冷物品 | 含冷负例 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in results.items():
        for phase in ("dev", "test"):
            f = d[phase]
            lines.append(f"| {NAMES[name]} | {PHASES[phase]} | {f['unseen_user_rows']:,} "
                         f"| {f['duplicate_negative_rows']:,} | {f['negative_conflict_rows']:,} "
                         f"| {f['cold_target_rows']:,} | {f['cold_negative_rows']:,} |")
    gt = g["test"]
    lines += [
        "",
        f"Grocery 测试行中 {gt['duplicate_negative_rows']/gt['rows']:.2%} 含重复负例，"
        f"平均有 {gt['distinct_negatives_per_row_mean']:.2f} 个不同负例。"
        "沿用原列表，同一高分负例出现多次会占据多个名次。"
        f"Grocery 全集有 {g['cold_items']} 个冷物品，涉及 {gt['cold_target_rows']/gt['rows']:.2%} 的测试目标。"
        "它们在训练图上没有正边，热门度为零。MovieLens 经过冷启动过滤，未覆盖这类推荐情形。",
        "",
        "## 热门度参照",
        "",
        "直接用物品在训练集中出现的次数打分，无需拟合，不参与主实验调参。"
        "调用 ReChorus 的 `BaseRunner.evaluate_method`，以得分不低于目标的候选数为目标名次，"
        "即并列时取最差名次。HR 为目标进入前 K 的比例。计算 NDCG 时，第 r 名命中计 1/log₂(1+r) 分，未命中计 0 分。"
        "表中数值按交互平均，适用于上述采样候选集。",
        "",
        "| 数据集 | 划分 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in results.items():
        for phase in ("dev", "test"):
            scores = d[phase]["popularity"]
            cells = [f"{scores[f'{metric}@{k}']:.5f}" for k in KS for metric in ("HR", "NDCG")]
            lines.append(f"| {NAMES[name]} | {PHASES[phase]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Grocery 的 {gt['cold_target_rows']} 条冷物品测试目标在并列规则下均排最后，"
        f"对应的热门度 NDCG@10 为 {gt['popularity_cold_ndcg10']:.5f}，其余测试目标为 "
        f"{gt['popularity_warm_ndcg10']:.5f}。这两组目标的难度也可能不同。",
        "",
        f"Grocery 与 MovieLens 测试中分别有 {gt['popularity_tie_rows']:,}、"
        f"{m['test']['popularity_tie_rows']:,} 行出现目标与负例同频。"
        "改为先对同一用户的交互求平均，再对用户等权平均，热门度测试 NDCG@10 分别为 "
        f"{gt['popularity_macro_ndcg10']:.5f} 和 {m['test']['popularity_macro_ndcg10']:.5f}。"
        "后一种平均仅用于说明用户权重的影响。",
        "",
        "在项目目录执行 `python audit_data.py` 可重新生成本附录。"
        "完整数值、文件 SHA-256 与时间边界保存在同目录的 `data_audit.json`。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = {name: audit(name) for name in NAMES}
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    (report / "data_audit.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
    appendix = markdown(results)
    (report / "数据核查.md").write_text(appendix, encoding="utf8")
    print(appendix)
