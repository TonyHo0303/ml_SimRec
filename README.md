# 基于 ReChorus 的 SimRec 复现与混合教师蒸馏

[本组代码仓库](https://github.com/TonyHo0303/ml_SimRec) · [原论文](https://doi.org/10.1145/3543507.3583196) · [作者实现](https://github.com/HKUDS/SimRec) · [ReChorus 框架](https://github.com/THUwangcy/ReChorus)

我们在 Amazon Grocery 和 MovieLens-1M 上复现了 SimRec，与 BPRMF、LightGCN 比较，并测试了六种改进。验证集选出的 Mix 让图教师提供高阶嵌入，再混合两个教师的排序偏好。推理时只需学生模型。

固定教师后，三个学生种子的采样 NDCG@10 均值相对原版分别提高 2.95% 和 2.42%。Switch 消融也有提升，现有结果尚不能证明混合比例本身带来额外收益。

优先阅读 [扩展版报告](report/SimRec课程报告_扩展版.md) 和 [扩展实验表](report/扩展结果.csv)。[初次复现报告](report/SimRec课程报告.md) 记录第一阶段，显示图片时请保持目录结构。[结果表](report/results.csv) 保留完整小数，含两个数据集、各五次训练和一次无需重训的残差校准。初次复现使用种子 2024，扩展版中原版学生、Mix 和 Switch 还使用种子 2025、2026 复核。

## 下载权重并复核结果

[GitHub Releases](https://github.com/TonyHo0303/ml_SimRec/releases/tag/weights-v1) 提供两个可选的权重包。下载其中一个到项目根目录，无需解压。代码 ZIP 内不含权重。

| 下载 | 内容 |
| --- | --- |
| [SimRec-Mix-2024.zip](https://github.com/TonyHo0303/ml_SimRec/releases/download/weights-v1/SimRec-Mix-2024.zip) · 3.9 MB | 两个数据集上种子 2024 的 Mix 学生，适合快速验证 |
| [SimRec-all-36.zip](https://github.com/TonyHo0303/ml_SimRec/releases/download/weights-v1/SimRec-all-36.zip) · 69.6 MB | [扩展结果表](report/扩展结果.csv) 对应的全部 36 个最佳检查点，包含上面两份权重 |

在 Python 3.10 环境中安装 PyTorch 和本项目依赖，按原实验的编号映射准备数据。下面的评测只用 CPU，无需训练或启动 tmux。

```bash
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare_grocery.py
python prepare_movielens.py
python replay_weights.py SimRec-Mix-2024.zip --full
```

下载完整包时将最后一行换为 `python replay_weights.py SimRec-all-36.zip --full`。省略 `--full` 可以只复核采样指标。以种子 2024 的 Mix 为例，Grocery 和 MovieLens-1M 的采样 NDCG@10 应分别约为 0.29497 和 0.31157，全库 NDCG@20 应分别约为 0.02596 和 0.09123。

[复核脚本](replay_weights.py) 按各模型的[评测记录](records/full/MovieLens_1M/2024/Mix.json)校验数据与每份权重的 SHA-256，严格加载模型并与报告逐项核对，允许的绝对误差为 0.0005。已准备数据时可用 `--data-dir` 指定两个数据集目录的上一级。另附[压缩包校验值](https://github.com/TonyHo0303/ml_SimRec/releases/download/weights-v1/SHA256SUMS)。

压缩包保留 `experiments/main` 和 `experiments/ideas` 两种路径。每个 `.pt` 仅保存验证集选定轮次的模型参数。Mix 等变体均用原版 SimRec 学生加载，无需教师缓存。图模型需要从相同划分重建训练图。包中没有优化器状态、原始数据或用户级预测。下文的 `verify_checkpoints.py` 用于从头训练后对照本地预测文件。

## 文件导航

| 文件 | 用途 |
| --- | --- |
| [SimRec.py](ReChorus/src/models/general/SimRec.py) | 基于 GeneralModel 的无图学生，含双层蒸馏和逐节点梯度权重 |
| [SimRecTeacher.py](ReChorus/src/models/general/SimRecTeacher.py) | 带自环、求和聚合的教师以及冻结表示导出 |
| [LightGCN.py](ReChorus/src/models/general/LightGCN.py) | 框架比较模型，保留默认无自环、均值聚合。稀疏图改用 CSR 构造，提取传播函数，允许设备迁移 |
| [BPRMF.py](ReChorus/src/models/general/BPRMF.py) | 原框架的矩阵分解基线 |
| [run.py](run.py) | 调用 BaseReader、模型、BaseRunner 优化器与评测。CourseRunner 将训练批次向量化，独立随机数流控制打乱与采负 |
| [原文核对](report/原文核对.md) | 原论文、作者代码和框架的对应关系 |
| [数据核查](report/数据核查.md) | 数据统计、候选检查和热门度参照 |

## 从源码复跑

本项目提供修改后的 ReChorus 源码、报告和汇总记录。原始数据、用户级结果、模型权重及作者仓库均未随附。请在本文件所在目录执行命令。在 Linux 的 Python 3.10 环境中使用匹配的 CUDA 版 PyTorch，另需 tmux 和 nvidia-smi。如果已解压提交包，请跳过克隆步骤。

```bash
git clone https://github.com/TonyHo0303/ml_SimRec.git
cd ml_SimRec
```

```bash
python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
export SIMREC_PYTHON="$(command -v python)"
python prepare_grocery.py
python prepare_movielens.py
python audit_data.py
python -m unittest discover -s tests -v
python run.py --preflight
```

数据脚本检查下载内容的 SHA-256。Grocery 原文件直接来自 ReChorus，MovieLens 预处理取 UTC+8 日期、验证和测试负采样种子 1、2。两组检查值见 [data_audit.json](report/data_audit.json)。使用数据须遵循原发布方的条件。

默认入口在一张空闲卡上依次运行两个数据集。脚本在名为 `simrec_course` 的分离式会话中等待没有计算进程且显存和利用率均很低的 GPU。可指定 `--physical` 限制物理编号。

```bash
bash launch.sh --seeds 2024
tmux attach -t simrec_course
```

本次服务器实跑经授权并行使用物理 GPU 6 与 7。仅在允许共享这两张卡时使用下列入口。它会检查每张卡至少有 12 GiB 可用显存，将每个 PyTorch 分配器的上限设为 8 GiB。两种启动方式任选其一，分离时按 `Ctrl+B` 再按 `D`，训练完成后会话自动结束。

```bash
bash launch_shared.sh
tmux attach -t simrec67
```

两种入口都在 `experiments/main/<数据集>/2024/` 写入结果。各模型以验证集 NDCG@10 首次取得最大值的轮次存档。再次运行会跳过输入及配置相同的已完成模型，中断的模型从头重训。复跑建议使用新解压目录保留旧记录。GPU 浮点归约和硬件差异可能改变结果。

## 核验与生成报告

训练结束后执行以下命令。汇总脚本会复算每个测试排名的贡献，核对数据哈希和最佳验证轮次，并生成报告及 CSV。校准版只在验证集上选择系数。图表、表格和报告按本次种子 2024 生成。

```bash
python verify_checkpoints.py
python plot_results.py
python summarize.py
```

如需复核移植误差，准备作者源码并运行独立数值测试。该测试使用合成张量，依赖原仓库导入的 tkinter。

```bash
git clone https://github.com/HKUDS/SimRec.git references/SimRec
git -C references/SimRec checkout 0b0f66ba8b64cf5e8d2ae3fd509df50438ede411
python tests/check_upstream.py
```

[ReChorus](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) 的许可证见 [LICENSE](ReChorus/LICENSE)。学生和专用教师根据 [HKUDS/SimRec](https://github.com/HKUDS/SimRec) 的算法实现移植。参考文献详见报告。

## 六种训练改进与全库评测

主报告为 [SimRec 课程报告·扩展版](report/SimRec课程报告_扩展版.md)。[扩展结果](report/扩展结果.csv) 每行对应一个已训练模型，采样和全库指标分列。种子复核重点比较原版和按验证集选出的改进方案，原始基线仅跑种子 2024。项目的 records 目录存放去除机器身份信息后的逐轮验证日志与汇总。原始实验的单种子报告保留作对照。

处理数据后，先按上文运行原版训练，得到专用教师和基线检查点。实跑共享 GPU 6、7 的脚本仅适用于已授权使用这两张物理卡的服务器。每个阶段等待其两个 tmux 窗口分别输出完成标志并退出后再执行下一阶段。

```bash
python run_ideas.py preflight
bash launch_ideas.sh screen
# 两个日志都出现 SCREEN_COMPLETE 后执行
python run_ideas.py select
bash launch_ideas.sh confirm
# 两个日志都出现 CONFIRM_COMPLETE 后，补跑 Switch 对照
bash launch_ideas.sh ablation
# 两个日志都出现 ABLATION_COMPLETE 后执行
python full_ranking.py
python eval_ideas.py
python diagnose_ideas.py
python benchmark_inference.py --student Mix
python plot_ideas.py
python report_ideas.py
```

扩展阶段会话为 `simrec_ideas`，用 `tmux attach -t simrec_ideas` 连接，先按 `Ctrl+B` 再按 `D` 分离。训练日志为 `experiments/ideas/{screen,confirm,ablation}_gpu{6,7}.log`。三个阶段复用种子 2024 的专用教师及辅助教师。项目中的 records 与训练输出分开存放。工作目录下可跳过已完成且数据哈希相同的任务。要从头重跑或修改配置，请使用新目录，避免混合实验记录。

- [SimRecPlus.py](ReChorus/src/models/general/SimRecPlus.py) 实现六种训练变化与 Switch 消融。[boundary_sampling.py](ReChorus/src/models/general/boundary_sampling.py) 生成边界样本。请用 [run_ideas.py](run_ideas.py) 启动，调度器负责绑定训练点击矩阵、独立随机源和冻结教师。
- `screen` 只按验证集保存最佳学生。选择规则是两数据集相对验证变化的算术平均，六组中取最大，记录在 `experiments/ideas/selection.json`。本次选中 Mix。复跑若选择发生改变，将推理计时命令中的 Mix 换为新选中方案。
- `confirm` 对种子 2024 做 Switch 对照，再用 2025、2026 成对训练原版和入选方案。另以 ablation 补上 Switch 的种子 2025 和 2026。训练变体的权重只含 users、items、W 三项，在测试和计时阶段以普通学生加载。
- [eval_ideas.py](eval_ideas.py) 在方案锁定后核对最佳轮、哈希及 CPU 重载结果，以固定候选和全库两种协议评估。[full_ranking.py](full_ranking.py) 支持独立重算全库，已有记录会检查版本和哈希。[诊断附录](report/分组分析.md) 说明频次和边界分组。[计时附录](report/推理耗时.md) 区分表征刷新和已缓存打分。
- [report_ideas.py](report_ideas.py) 生成扩展结果表、三种子汇总和报告的数值章节，讨论和摘要是对本次具体数据的分析。重跑后若结果变化，需重新解释。验证集诊断可用 `python exploration/probe.py` 与 `python exploration/boundary.py` 复算。
