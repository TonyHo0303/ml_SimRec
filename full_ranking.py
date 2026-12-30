"""CPU-only full-catalog test of saved ReChorus models, with equal weight per user.

    python full_ranking.py
    python full_ranking.py --seeds 2024 2025 --models SimRec --extra NewA NewB
    python full_ranking.py --datasets MovieLens_1M --models --extra NewA

The first command evaluates the five main models; passing an empty --models
list evaluates only the named extras. The output NPZ stores aligned arrays
user, n_pos, n_candidates, top20 and one per-user array per metric.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from run import BaseReader, DATASETS, MODELS, ROOT, config, SimRec, SimRecTeacher

EXPERIMENTS = ROOT / "experiments"
KS = (10, 20)
METRICS = [f"{m}@{k}" for k in KS for m in ("Recall", "NDCG")]


def user_sets(corpus):
    """All test positives per user are relevant simultaneously. No sampled negatives."""
    dev = corpus.data_df["dev"].groupby("user_id").item_id.agg(set).to_dict()
    test = corpus.data_df["test"].groupby("user_id").item_id.agg(set).to_dict()
    seen = {}
    for u, targets in test.items():
        seen[u] = corpus.train_clicked_set[u] | dev.get(u, set()) | {0}
        if seen[u] & targets:
            raise ValueError(f"Test contains an excluded item for user {u}")
        if corpus.n_items - len(seen[u]) < max(KS):
            raise ValueError(f"Fewer than {max(KS)} eligible items for user {u}")
    return seen, test


def metrics(hits, n_pos):
    """Binary relevance, IDCG@K computed from min(K, total held-out positives)."""
    discount = 1 / np.log2(np.arange(2, max(KS) + 2))
    ideal = discount.cumsum()
    dcg = np.cumsum(hits * discount, axis=1)
    result = {}
    for k in KS:
        result[f"Recall@{k}"] = hits[:, :k].sum(axis=1) / n_pos
        result[f"NDCG@{k}"] = dcg[:, k - 1] / ideal[np.minimum(k, n_pos) - 1]
    return result


def embeddings(model):
    if isinstance(model, SimRec):
        return model.encode()
    if isinstance(model, MODELS["BPRMF"]):
        return model.u_embeddings.weight, model.i_embeddings.weight
    layers = model.encoder.propagate()
    table = sum(layers) if isinstance(model, SimRecTeacher) else torch.stack(layers, 1).mean(1)
    return table.split([model.user_num, model.item_num])


@torch.inference_mode()
def rank_all(users, items, seen, targets, batch_size):
    """Keep model encodings in native precision and accumulate dot products in float64."""
    users, items = users.double(), items.double()
    ids = np.array(sorted(targets), dtype=np.int64)
    n_pos = np.array([len(targets[u]) for u in ids])
    n_candidates = np.array([len(items) - len(seen[u]) for u in ids])
    top = np.empty((len(ids), max(KS)), dtype=np.int32)
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        scores = users[batch] @ items.T
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite catalog scores")
        # Columns are in ascending ID order, so stable sorting breaks ties by item ID.
        values = scores.numpy()
        for row, uid in enumerate(batch):
            values[row, list(seen[uid])] = -np.inf
        top[start:start + len(batch)] = torch.argsort(
            scores, dim=1, descending=True, stable=True)[:, :max(KS)].numpy()
    hits = np.array([[i in targets[u] for i in rec] for u, rec in zip(ids, top)])
    return dict(user=ids, n_pos=n_pos, n_candidates=n_candidates, top20=top, **metrics(hits, n_pos))


@torch.inference_mode()
def check_sample(model, corpus, arrays):
    """Verify against direct ReChorus forward, separate filtering and scalar metrics."""
    frames = corpus.data_df
    positions = np.unique([0, len(arrays["user"]) // 2, len(arrays["user"]) - 1,
                           arrays["n_pos"].argmax()])
    ids = torch.from_numpy(arrays["user"][positions])
    items = torch.arange(1, corpus.n_items).expand(len(ids), -1)
    scores = model(dict(user_id=ids, item_id=items, batch_size=len(ids), phase="test"))["prediction"]
    for idx, uid, row in zip(positions, ids.tolist(), scores.tolist()):
        def clicked(phase):
            df = frames[phase]
            return set(df.item_id[df.user_id == uid])
        blocked = clicked("train") | clicked("dev")
        target = clicked("test")
        candidates = [i for i in range(1, corpus.n_items) if i not in blocked]
        ranked = sorted(candidates, key=lambda i: (-row[i-1], i))[:max(KS)]
        np.testing.assert_array_equal(ranked, arrays["top20"][idx])
        for k in KS:
            ranks = [r for r, i in enumerate(ranked[:k], 1) if i in target]
            dcg = sum(1 / math.log2(1 + r) for r in ranks)
            ideal = sum(1 / math.log2(1 + r) for r in range(1, min(k, len(target)) + 1))
            np.testing.assert_allclose(arrays[f"Recall@{k}"][idx], len(ranks) / len(target))
            np.testing.assert_allclose(arrays[f"NDCG@{k}"][idx], dcg / ideal)
    return ids.tolist()


def checkpoint(root, dataset, seed, name):
    relative = Path(dataset) / str(seed) / f"{name}.pt"
    main = root / "main" / relative
    if name in MODELS and main.is_file():
        return main
    return root / "ideas" / relative


def evaluate(corpus, sets, dataset, seed, name, hashes, batch_size):
    source = checkpoint(EXPERIMENTS, dataset, seed, name)
    out = EXPERIMENTS / "full" / dataset / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    meta, data = out / f"{name}.json", out / f"{name}.npz"
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    if meta.exists() or data.exists():
        if meta.is_file() and data.is_file():
            prior = json.loads(meta.read_text())
            if (prior["checkpoint_sha256"] == fingerprint and prior["sha256"] == hashes
                    and prior["npz_sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()):
                print("Already evaluated", dataset, seed, name, flush=True)
                return
        raise FileExistsError(f"Incomplete or different prior results in {out} for {name}")
    if source.with_suffix(".json").is_file():
        trained = json.loads(source.with_suffix(".json").read_text())
        if "sha256" in trained and trained["sha256"] != hashes:
            raise ValueError(f"Data hashes differ from {source}")
    base = name if name in MODELS else "SimRec"
    args = config(base, dataset, source.parent, "cpu", seed)
    args.train, args.teacher_path = 0, ""
    model = MODELS[base](args, corpus).eval()
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        result = rank_all(*embeddings(model), *sets, batch_size)
        checked = check_sample(model, corpus, result)
    summary = {key: float(result[key].mean()) for key in METRICS}
    with data.open("xb") as f:
        np.savez_compressed(f, **result)
    record = dict(dataset=dataset, seed=seed, model=name, checkpoint=str(source.relative_to(ROOT)),
                  checkpoint_sha256=fingerprint, sha256=hashes,
                  npz_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), device="cpu",
                  protocol="test positives per user, exclude ID 0 and train+dev, ties by ascending item ID",
                  aggregation="user macro", users=len(result["user"]), positives=int(result["n_pos"].sum()),
                  catalog=int(corpus.n_items - 1), checked_users=checked, test=summary)
    with meta.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print(dataset, seed, name, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024])
    parser.add_argument("--models", nargs="*", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--extra", nargs="+", default=[], help="Student checkpoint names in experiments/ideas")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1 or not (args.models or args.extra):
        parser.error("Choose a positive batch size and at least one model")
    if any(Path(n).name != n or not n or n in MODELS for n in args.extra):
        parser.error("Use --extra for new model names only, without directories")
    torch.set_num_threads(4)
    for dataset in args.datasets:
        cfg = config("BPRMF", dataset, EXPERIMENTS, "cpu", args.seeds[0])
        hashes = {key: hashlib.sha256((Path(cfg.path) / dataset / f"{key}.csv").read_bytes()).hexdigest()
                  for key in ("train", "dev", "test")}
        corpus = BaseReader(cfg)
        sets = user_sets(corpus)
        for seed in args.seeds:
            for name in args.models + args.extra:
                evaluate(corpus, sets, dataset, seed, name, hashes, args.batch_size)


if __name__ == "__main__":
    main()
