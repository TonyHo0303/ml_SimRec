## 参考文献与材料

1. Lianghao Xia, Chao Huang, Jiao Shi, Yong Xu. [Graph-less Collaborative Filtering](https://doi.org/10.1145/3543507.3583196). The Web Conference, 2023. 公式编号按[所给预印本 v3](https://arxiv.org/abs/2303.08537v3)。[作者代码，版本 0b0f66b](https://github.com/HKUDS/SimRec/tree/0b0f66ba8b64cf5e8d2ae3fd509df50438ede411)。
2. Jiayu Li 等. ReChorus2.0: A Modular and Task-Flexible Recommendation Library. RecSys, 2024. [框架代码，版本 c164ec4](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)。
3. Steffen Rendle 等. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009. [框架 BPRMF 实现](https://github.com/THUwangcy/ReChorus/blob/c164ec4303cc20ddcfbd1b57de366a481811d1e5/src/models/general/BPRMF.py)。
4. Xiangnan He 等. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR, 2020. [框架 LightGCN 实现](https://github.com/THUwangcy/ReChorus/blob/c164ec4303cc20ddcfbd1b57de366a481811d1e5/src/models/general/LightGCN.py)。
5. F. Maxwell Harper, Joseph A. Konstan. [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). ACM TiiS, 2015. [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/)。
6. [ReChorus 数据与处理笔记本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data)。使用 Grocery and Gourmet Food 的预处理版本以及 MovieLens-1M 的 Top-K 处理流程。

## 附录索引

- [论文公式与作者实现核对](原文核对.md)
- [数据划分与候选集核查](数据核查.md)
- [运行环境、源代码与复现步骤](../README.md)
- [36 组最佳权重与 Mix 快速复核包](https://github.com/TonyHo0303/ml_SimRec/releases/tag/weights-v1)
