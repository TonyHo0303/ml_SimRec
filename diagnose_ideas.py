"""Post-selection diagnostics for 2024 only. Read saved rankings, never fit a model.

Run after 'python run_ideas.py select' and 'python eval_ideas.py --stage screen'.
Only the training split determines the item-frequency threshold.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
IDEAS = EXPERIMENTS / "ideas"
DATASETS = {"Grocery_and_Gourmet_Food": "Grocery", "MovieLens_1M": "MovieLens-1M"}
PAIR = ["user_id", "item_id"]
BINS = {"cold": "冷物品", "low": "低频", "high": "高频", "all": "全部"}
SEED = 2024


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def divide(a, b):
    return float(a / b) if b else None


def load(root, ds, name, hashes):
    path = root / ds / str(SEED) / (name + ".npz")
    meta = read(path.with_suffix(".json"))
    if (meta["dataset"], meta["model"], meta["seed"], meta["sha256"]) != (ds, name, SEED, hashes):
        raise ValueError(f"Wrong model or data split for {path}")
    if "npz_sha256" in meta and hashlib.sha256(path.read_bytes()).hexdigest() != meta["npz_sha256"]:
        raise ValueError(f"Saved results changed for {path}")
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw), meta["test"]


def aligned_ranks(raw, targets, expected):
    """Pair by positive IDs. Never assume the raw TSV and BaseReader have the same order."""
    keys = pd.MultiIndex.from_arrays([raw["user"], raw["item"]])
    indices = keys.get_indexer(targets)
    if len(keys) != len(targets) or (indices < 0).any():
        raise ValueError("Sampled rankings and test targets differ")
    rank = raw["rank"][indices]
    if not np.all((1 <= rank) & (rank <= 100)):
        raise ValueError("Invalid sampled rank")
    np.testing.assert_allclose((rank <= 10).mean(), expected["HR@10"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(((rank <= 10) / np.log2(rank+1)).mean(),
                               expected["NDCG@10"], atol=1e-12, rtol=0)
    return rank


def transitions(student, teacher, variant):
    """Separate recovered hits from new hits and losses, always conditioned on original models."""
    s, t, v = (r <= 10 for r in (student, teacher, variant))
    change = v / np.log2(variant + 1) - s / np.log2(student + 1)
    masks = {"teacher_only": t & ~s, "student_only": s & ~t, "both": s & t, "neither": ~s & ~t}
    groups = {}
    for key, mask in masks.items():
        n, hits = int(mask.sum()), int(v[mask].sum())
        groups[key] = dict(n=n, hits=hits, misses=n-hits, hit_rate=divide(hits, n),
                           miss_rate=divide(n-hits, n), delta_ndcg10_contribution=float(change[mask].sum()/len(s)))
    gain = groups["teacher_only"]["hits"] + groups["neither"]["hits"]
    loss = groups["student_only"]["misses"] + groups["both"]["misses"]
    if gain-loss != int(v.sum()-s.sum()):
        raise AssertionError("Hit decomposition failed")
    return dict(groups=groups, n=len(s), student_hits=int(s.sum()), teacher_hits=int(t.sum()),
                variant_hits=int(v.sum()), gains=gain, losses=loss, net=gain-loss,
                delta_hr10=float(v.mean()-s.mean()), delta_ndcg10=float(change.mean()))


def frequency_groups(train_items, catalog):
    freq = np.bincount(train_items, minlength=catalog+1)[1:]
    median = float(np.median(freq[freq > 0]))
    masks = dict(cold=freq == 0, low=(freq > 0) & (freq <= median),
                 high=freq > median, all=np.ones(catalog, dtype=bool))
    return median, masks


def by_frequency(test, raw, bins):
    """Micro recall counts positive interactions. Coverage counts distinct recommended items."""
    users, top = raw["user"], raw["top20"]
    catalog = len(bins["all"])
    expected_users, row, sizes = np.unique(test.user_id.to_numpy(), return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(users, expected_users)
    np.testing.assert_array_equal(raw["n_pos"], sizes)
    if (top.shape != (len(users), 20) or top.min() < 1 or top.max() > catalog
            or (np.diff(np.sort(top, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid top-20 recommendation list")
    items = test.item_id.to_numpy()
    hits = (top[row] == items[:, None]).any(axis=1)
    np.testing.assert_allclose(np.bincount(row, weights=hits)/sizes, raw["Recall@20"], atol=1e-12)
    slots = np.bincount(top.ravel(), minlength=catalog+1)[1:]
    out = {}
    for key, mask in bins.items():
        relevant = mask[items-1]
        n, found = int(relevant.sum()), int(hits[relevant].sum())
        available, covered = int(mask.sum()), int(np.count_nonzero(slots[mask]))
        out[key] = dict(targets=n, hits=found, recall20=divide(found, n), catalog_items=available,
                        recommended_items=covered, coverage20=divide(covered, available),
                        slots=int(slots[mask].sum()), slot_share=float(slots[mask].sum()/top.size))
    return out


def diagnose(ds):
    folder = ROOT / "ReChorus" / "data" / ds
    paths = {p: folder / (p + ".csv") for p in ("train", "dev", "test")}
    hashes = {p: hashlib.sha256(f.read_bytes()).hexdigest() for p, f in paths.items()}
    frames = {p: pd.read_csv(f, sep="\t", usecols=PAIR) for p, f in paths.items()}
    all_items = pd.concat([frame.item_id for frame in frames.values()])
    catalog = int(all_items.max())
    if all_items.min() != 1 or catalog != all_items.nunique():
        raise ValueError("Expected a dense item catalog starting at 1")
    test = frames["test"]
    targets = pd.MultiIndex.from_frame(test[PAIR])
    if not targets.is_unique:
        raise ValueError("Duplicate test pairs prevent one-to-one comparison")
    median, bins = frequency_groups(frames["train"].item_id, catalog)
    tail = {}
    for name in ("SimRec", "Tail"):
        raw, scores = load(EXPERIMENTS / "full", ds, name, hashes)
        np.testing.assert_allclose(raw["Recall@20"].mean(), scores["Recall@20"], atol=1e-12)
        tail[name] = by_frequency(test, raw, bins)
    ranks = {}
    for name in ("SimRec", "SimRecTeacher", "Boundary", "Consensus"):
        root = EXPERIMENTS / "main" if name in ("SimRec", "SimRecTeacher") else IDEAS / "sampled"
        raw, scores = load(root, ds, name, hashes)
        ranks[name] = aligned_ranks(raw, targets, scores)
    sampled = {name: transitions(ranks["SimRec"], ranks["SimRecTeacher"], ranks[name])
               for name in ("Boundary", "Consensus")}
    return dict(sha256=hashes, users=int(test.user_id.nunique()), targets=len(test), catalog=catalog,
                median_frequency=median, tail=tail, sampled=sampled)


def ratio(n, d):
    return f"{n:,}/{d:,}（{n/d:.2%}）" if d else "—"


def markdown(results):
    lines = [
        "# 补充分析｜按物品频次与原模型命中情况分组",
        "",
        "仅检查种子 2024 的已保存测试排序。分组结果用于解释模型变化，不参与方案选择。"
        "以下两节的候选范围和统计单位不同。",
        "",
        "## Tail 对低频物品的影响",
        "",
        "按每个物品在训练集的交互次数分组。对训练中出现过的物品等权取中位数，各数据集独立计算。"
        "频次为零的冷物品单列，中位数处的同频物品全部归入低频组。",
        "",
    ]
    for ds, d in results.items():
        m = d["median_frequency"]
        lines.append(f"- {DATASETS[ds]} 的中位数为 {m:g} 次。低频为 1 至 {int(m)} 次，高频为 {int(m)+1} 次及以上。")
    lines += [
        "",
        "每位用户从全库中排除训练和验证已见物品，取前 20 项。分组 Recall@20 的分子为进入推荐列表的组内目标数，"
        "分母为组内测试目标数，每条交互等权。因此同一用户有多个目标时，总体结果可能不同于按用户等权的主表。"
        "覆盖率为所有测试用户的推荐列表合并去重后，覆盖的组内物品数占该组目录物品数的比例。"
        "“全部”行给出全目录覆盖率。分母为零时显示 —。",
        "",
        "| 数据集 | 频次 | SimRec 召回 | Tail 召回 | SimRec 覆盖率 | Tail 覆盖率 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds, d in results.items():
        for key, label in BINS.items():
            models = [d["tail"][m][key] for m in ("SimRec", "Tail")]
            cells = [ratio(m[n], m[den]) for n, den in (("hits", "targets"), ("recommended_items", "catalog_items"))
                     for m in models]
            lines.append(f"| {DATASETS[ds]} | {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "覆盖率只衡量推荐过多少种物品。将更多推荐位置分配给低频物品，也可能降低总体命中。"
        "不同数据集的测试用户数量和物品规模不同，宜在同一数据集内比较。",
        "",
        "## Boundary 与 Consensus 改变了哪些命中",
        "",
        "在同一条测试交互的 1 个目标和 99 个固定负例中，目标排入前 10 名算命中。"
        "以原版 SimRec 和专用教师 SimRecTeacher 的命中情况划分四个互斥组。"
        "各格为改进模型在该组中发生指定事件的条数、组大小和比例。"
        "“均中丢失”统计改进模型未命中的条数，其余三列统计命中的条数。",
        "",
        "| 数据集 | 方案 | 仅教师命中后恢复 | 仅学生命中后保留 | 均中丢失 | 均未中后新增 | 净增命中 | ΔNDCG@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, d in results.items():
        for name, row in d["sampled"].items():
            g = row["groups"]
            cells = [ratio(g[key]["misses" if key == "both" else "hits"], g[key]["n"])
                     for key in ("teacher_only", "student_only", "both", "neither")]
            lines.append(f"| {DATASETS[ds]} | {name} | " + " | ".join(cells)
                         + f" | {row['net']:+,} | {row['delta_ndcg10']:+.6f} |")
    lines += [
        "",
        "净增命中等于仅教师命中后恢复的条数，加上均未命中后新增的条数，再扣除原学生独有命中和双方共同命中的损失。"
        "ΔNDCG@10 为改进模型减去原版 SimRec。命中条数没有变化时，前十名内的顺序变化仍会影响 NDCG。"
        "这里的“恢复”只描述同一目标的排序变化，不能证明模型学到了某个特定训练物品对。",
        "",
        "用 `python diagnose_ideas.py` 从已保存的排序重建本附录。各组分母、命中、未命中、推荐位置占比及指标差额见 `subgroups.json`。",
    ]
    return "\n".join(lines) + "\n"


def main():
    selected = read(IDEAS / "selection.json")
    if selected["winner"] not in selected["gains"]:
        raise ValueError("Missing locked selection")
    results = {ds: diagnose(ds) for ds in DATASETS}
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    output = dict(seed=SEED, selected=selected["winner"], datasets=results)
    (report / "subgroups.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (report / "分组分析.md").write_text(markdown(results), encoding="utf8")
    print("Saved report/subgroups.json and report/分组分析.md")


if __name__ == "__main__":
    main()
