"""Compare frozen ReChorus checkpoints on CPU. No training or teacher is needed.

Run python benchmark_inference.py [--student NAME] from simrec_course.
An optional student must use the original SimRec state_dict and prediction rule.
"""
import argparse
import hashlib
import json
import os
import platform
import random
from pathlib import Path
from time import perf_counter_ns

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import torch

from run import BaseReader, DATASETS, MODELS, ROOT, config, save_json

SEED, BATCH, WARMUP, REPEATS = 2024, 256, 10, 60
BASELINES = ("BPRMF", "LightGCN", "SimRec")
DATA_LABELS = {"Grocery_and_Gourmet_Food": "Grocery", "MovieLens_1M": "MovieLens-1M"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def representations(model):
    """Full user/item tables, mirroring each model's inference encoder."""
    if isinstance(model, MODELS["BPRMF"]):
        return model.u_embeddings.weight, model.i_embeddings.weight
    if isinstance(model, MODELS["LightGCN"]):
        whole = torch.stack(model.encoder.propagate(), dim=1).mean(dim=1)
        return whole[:model.user_num], whole[model.user_num:]
    if isinstance(model, MODELS["SimRec"]):
        return model.encode()
    raise TypeError(type(model))


def score(tables, users, candidates):
    """Apply one identical gather and dot-product implementation to all models."""
    user_table, item_table = tables
    return (user_table[users, None, :] * item_table[candidates]).sum(dim=-1)


def sample_batches(frame, batch_size, count):
    rng = np.random.default_rng(SEED)
    users = torch.as_tensor(frame.user_id.to_numpy(), dtype=torch.long)
    candidates = torch.as_tensor(np.column_stack([frame.item_id, frame.neg_items.to_list()]),
                                 dtype=torch.long)
    if candidates.shape[1] != 100 or candidates.min() < 1:
        raise ValueError("Expected one target and 99 non-padding negatives")
    indices = np.stack([rng.choice(len(frame), batch_size, replace=False) for _ in range(count)])
    return [(users[idx], candidates[idx]) for idx in indices], indices


def stats(values):
    median, p90 = np.percentile(values, [50, 90], method="linear")
    return dict(median_ms=float(median), p90_ms=float(p90), samples_ms=values)


@torch.inference_mode()
def measure(models, batches, warmup):
    # Check the common timing path against native forward, including graph pooling.
    u, c = batches[0]
    cache = {}
    jobs = []
    times = {}
    for name, model in models.items():
        if model.training or any(p.device.type != "cpu" or p.requires_grad for p in model.parameters()):
            raise ValueError("Frozen CPU models in eval mode required")
        cache[name] = representations(model)
        reference = model(dict(user_id=u, item_id=c, batch_size=len(u), phase="test"))["prediction"]
        torch.testing.assert_close(score(cache[name], u, c), reference, atol=0, rtol=0)
        phases = ["cached", "uncached"]
        if not isinstance(model, MODELS["BPRMF"]):
            phases.append("refresh")
        times[name] = {phase: [] for phase in phases}
        jobs.extend((name, phase) for phase in phases)

    schedule = random.Random(SEED)
    for step, (users, candidates) in enumerate(batches):
        schedule.shuffle(jobs)
        for name, phase in jobs:
            model, tables = models[name], cache[name]
            start = perf_counter_ns()
            if phase == "refresh":
                output = representations(model)
            elif phase == "cached":
                output = score(tables, users, candidates)
            else:
                output = score(representations(model), users, candidates)
            elapsed = (perf_counter_ns() - start) / 1e6
            del output
            if step >= warmup:
                times[name][phase].append(elapsed)
    return {name: {key: stats(samples) for key, samples in phases.items()}
            for name, phases in times.items()}


def benchmark(dataset, student):
    main = ROOT / "experiments" / "main" / dataset / str(SEED)
    paths = {name: main / f"{name}.pt" for name in BASELINES}
    if student:
        paths[student] = ROOT / "experiments" / "ideas" / dataset / str(SEED) / f"{student}.pt"
    corpus = BaseReader(config("BPRMF", dataset, main, "cpu", SEED))
    hashes = {split: sha256(Path(corpus.prefix) / dataset / f"{split}.csv")
              for split in ("train", "dev", "test")}
    models = {}
    for name, path in paths.items():
        architecture = "SimRec" if name == student else name
        args = config(architecture, dataset, main, "cpu", SEED)
        args.train, args.teacher_path = 0, ""
        if name in BASELINES:
            previous = json.loads(path.with_suffix(".json").read_text())
            if previous["sha256"] != hashes:
                raise ValueError(f"Splits differ from training for {path}")
        model = MODELS[architecture](args, corpus)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[name] = model.requires_grad_(False).eval()

    batches, indices = sample_batches(corpus.data_df["test"], BATCH, WARMUP + REPEATS)
    timing = measure(models, batches, WARMUP)
    for name, result in timing.items():
        result["checkpoint"] = str(paths[name].relative_to(ROOT))
        result["checkpoint_sha256"] = sha256(paths[name])
        print(dataset, name, {key: round(value["median_ms"], 4) for key, value in result.items()
                              if isinstance(value, dict)}, flush=True)
    return dict(users=int(corpus.n_users - 1), items=int(corpus.n_items - 1),
                train_edges=len(corpus.data_df["train"]), data_sha256=hashes,
                batch_indices_sha256=hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
                models=timing)


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def report(record, json_path):
    lines = [
        "# 附录　冻结模型的 CPU 推理耗时",
        "",
        f"在同一台 {record['cpu']} 服务器上使用 PyTorch {record['torch']} 的 CPU 算子，"
        f"嵌入和打分使用 FP32，算子内和算子间线程数均为 1。模型均为种子 {SEED} 的验证集最优权重，"
        "关闭梯度并切换至评估模式。学生无需加载教师。",
        "",
        f"每轮从测试集无放回抽取 {BATCH} 条交互，轮间独立抽样。每条沿用 1 个目标和 99 个负项。"
        f"同轮模型和打分方式共享同一批查询与候选，计时顺序随机打乱。各项先预热 {WARMUP} 次，"
        f"再测 {REPEATS} 次。表内为**中位数 / 第 90 百分位数**，单位为毫秒。"
        "前向结果与原模型接口在首批逐元素核对。",
        "",
        "| 数据集 | 模型 | 全表刷新（毫秒/次） | 缓存打分（毫秒/批） | 逐批重算并打分（毫秒/批） |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset, row in record["datasets"].items():
        for name, result in row["models"].items():
            cells = [DATA_LABELS[dataset], name.replace("|", r"\|")]
            for phase in ("refresh", "cached", "uncached"):
                s = result.get(phase)
                cells.append(f"{s['median_ms']:.3f} / {s['p90_ms']:.3f}" if s else "无需刷新")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "全表刷新指一次性生成所有用户与物品的最终向量。LightGCN 在已归一化的训练图上做两层稀疏传播并取层均值，"
        "SimRec 对两张嵌入表做共享残差变换，BPRMF 直接使用参数表。缓存打分对所有模型统一执行查表和内积。"
        "逐批重算在同一次计时中生成表示并打分，BPRMF 只取出原参数表。",
        "",
    ])
    for dataset, row in record["datasets"].items():
        graph = row["models"]["LightGCN"]
        student = row["models"]["SimRec"]
        lines.append(
            f"{DATA_LABELS[dataset]} 的训练图有 {row['train_edges']:,} 条交互。"
            f"SimRec 和 LightGCN 的全表刷新耗时中位数分别为 {student['refresh']['median_ms']:.3f} 和"
            f" {graph['refresh']['median_ms']:.3f} 毫秒，缓存后每批打分中位数相差"
            f" {abs(student['cached']['median_ms'] - graph['cached']['median_ms']):.3f} 毫秒。"
        )
        lines.append("")
    lines.extend([
        "表格衡量的是本机批量计算耗时。允许缓存时，图传播的开销可分摊到多批查询中。"
        "若每次刷新可服务 $M$ 批，平均每批的计算成本可粗估为缓存打分耗时加一次刷新耗时的 $1/M$。"
        "本实验未计入数据读取、图构建、候选召回、排序和网络传输。不同硬件、稀疏算子实现及服务器负载均会影响时延，"
        "不能将逐批重算的差距直接解释为在线服务加速比。",
        "",
        f"原始逐次计时、权重校验值和抽样设置见 [实验记录](../experiments/benchmark/{json_path.name})。",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", help="Also include experiments/ideas/<dataset>/2024/NAME.pt")
    student = parser.parse_args().student
    if student is not None and (not student or student in BASELINES or Path(student).name != student):
        parser.error("Expected a distinct student name without path components")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    record = dict(cpu=cpu_name(), torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                  device="cpu", intra_threads=torch.get_num_threads(), inter_threads=torch.get_num_interop_threads(),
                  batch_size=BATCH, candidates=100, embedding_dim=32, dtype="float32",
                  seed=SEED, warmup=WARMUP, repeats=REPEATS, timer="perf_counter_ns", unit="ms",
                  sampling="np.random.default_rng(seed).choice(n_test, batch_size, replace=False) each step",
                  order="random.Random(seed).shuffle(jobs) each step", percentile="linear",
                  datasets={ds: benchmark(ds, student) for ds in DATASETS})
    path = ROOT / "experiments" / "benchmark" / ("cpu.json" if not student else f"cpu_{student}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, record)
    dest = ROOT / "report" / "推理耗时.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(report(record, path))
    print(path, dest, sep="\n")


if __name__ == "__main__":
    main()
