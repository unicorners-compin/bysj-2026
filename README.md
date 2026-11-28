# bysj-2026

西电本科毕业设计 2026 — 三个课题原型代码（同一仓库、三个子目录）。

指导教师：任智源（西安电子科技大学通信工程学院）。

| 目录 | 课题 | 学生 | 年级与专业 | 学号 |
|------|------|------|------------|------|
| `01-latency-aware-early-exit` | 时延感知早退（推理/服务路径） | 李炫 | 2023级通信工程 | 23009100101 |
| `02-self-describing-fault-recovery` | 自描述故障恢复 | 史雅斐 | 2023级通信工程 | — |
| `03-comm-aware-scheduling` | 通信负载感知调度 | 闫昉炜 | 2023级通信工程 | 23009101169 |

## 学生使用说明

准备答辩时，可以先[下载完整答辩包](./bysj-2026-defense.zip?raw=1)查看已有数据和图表。需要自己重跑时，下载或克隆本仓库的 `main` 分支，在含有 `reproduce.py` 的根目录打开终端，先执行 `python -m pip install numpy matplotlib`，再运行自己课题对应的一行命令。

| 学生 | 复现命令 | 答辩时应能说明的问题 |
|---|---|---|
| 李炫 | `python reproduce.py --topic 01 --out defense-results` | 在相同网络条件和时延预算下，早退比例、分类准确率和超时率如何变化？默认使用三组已训练模型的逐样本出口预测。 |
| 史雅斐 | `python reproduce.py --topic 02 --out defense-results` | 工作进程在哪一阶段被终止？三种策略分别从哪里恢复？用逐次记录中的退出码、结果摘要和参考摘要核对。 |
| 闫昉炜 | `python reproduce.py --topic 03 --out defense-results` | 哪些负载条件下发生了迁移？结合迁移次数和八个节点各自的利用率，解释调度策略的效果。 |

运行结束后打开 `defense-results/<自己的课题目录>/figs/`。按下方[论文图表对照](#答辩复现)找到对应 CSV 和图文件，使用同一次运行的结果更新论文和答辩 PPT。再次运行同一课题时，把 `--out` 改为新目录，例如 `defense-results-2`，方便保留两次记录。

## 仿真与图

各课题 `figs/` 下的 CSV/PNG 由对应目录内：

```bash
python3 -m src.experiment
```

生成（固定随机种子，可复现）。全部为 **Python 教学原型**：01 使用在 MNIST 上真实训练的两出口 CNN 的出口输出，链路时延在 Python 进程内计算（稳定、中等波动、强波动三种网络，紧/中/松三档预算）；
02 含单进程事件驱动仿真，以及本机多进程故障恢复原型（1 个协调进程 + 至少 3 个工作进程，可在运行中杀死一个工作进程）；03 为单进程离散事件仿真。论文引用时，01 应区分模型预测与模拟链路时延，02 应注明使用事件仿真还是本机多进程实测，03 应注明使用离散事件仿真或静态放置实验。

依赖：`matplotlib`、`numpy`（见各目录 `requirements.txt`）；01 的 `src.train` 另需 `torch`（CPU 即可）。


## 答辩复现

在仓库根目录执行以下命令。每个课题在新目录中从源码运行，实验结束会检查主要实验组合、重复次数和输出文件。可用 `--topic 01`、`--topic 02` 或 `--topic 03` 单独运行。再次执行请指定新的输出目录。

```sh
python -m pip install numpy matplotlib
python reproduce.py --out defense-results
```

结果位于 `defense-results/<课题目录>/figs/`。其中 `tables/table_5_XX.csv` 对应论文第五章的表号。准确率、超时率、利用率等比例在 CSV 中取 0 到 1，正文以百分数展示时乘以 100；标准差按独立重复计算。调度的 `grid_node_load.csv` 和 `grid_node_load.png` 单列 8 个节点的利用率。故障恢复采用本机多进程，建议在空闲机器上单独运行 02 后引用墙钟时间。中文图在 Windows 使用微软雅黑，Linux 建议安装 Noto Sans CJK。

| 论文内容 | 源数据或图表（相对于对应 figs 目录） |
|---|---|
| 01 表 5-2 至 5-4、图 5-1 和 5-2 | `thesis/model_accuracy.csv`、`train_log.csv`、`thesis/exit1_calibration.csv`、`thesis/confidence_measure_comparison.csv` |
| 01 表 5-5 至 5-10、图 5-3 至 5-6 | `thesis/params_selected.csv`、`thesis/main_results_summary.csv`、`thesis/budget_sweep.csv`、`thesis/tradeoff_mid_budget.csv`。图 5-3 对应 `fig5_exit_stage_distribution.png`，图 5-4 对应 `fig3_tradeoff_mid_budget.png`，图 5-5 对应 `fig4_timeout_vs_budget.png`。普通分类准确率与时延另见 `thesis/accuracy_latency.png`。 |
| 01 三逻辑节点、时变链路、阶段耗时（表 5-11 至 5-13、图 5-7） | `thesis/k3_relay_results.csv`、`thesis/dynamic_network_results.csv`、`thesis/fig7_dynamic_network.png`、`compute_timing.csv` |
| 01 新版波动网络结果 | `regime_budget_per_seed.csv`、`regime_budget_summary.csv`、`params_selected.csv`，预算 12/20/80 ms；论文原配置使用 10/30/80 ms，文件在 `thesis/`。 |
| 02 表 5.2 和 5.3 | `defense_fault_summary.csv`。表 5.2 选 `stage=1, timing=during`，按 A/B/C 与策略列恢复时间。表 5.3 再选 B，取重复计算时间、无故障传输字节和恢复装载字节。 |
| 02 故障窗口、正确性与存储开销 | `defense_fault_runs.csv` 每次一行，含终止进程退出码、结果摘要与参考摘要。三个阶段 × 三个时机 × 三种规模 × 三种策略 × 五次重复。`dedup_entries` 为去重项数，`dedup_serialized_bytes` 为去重表序列化大小，`retained_checkpoint_bytes` 为保留检查点的序列化字节数。终态确认后杀进程时，该任务恢复等待计零。 |
| 02 图 5-1 和 5-2 | `recovery_action_distribution.png`、`transient_retry_histogram.png` 为故障策略仿真图。真实进程终止实验见 `defense_fault_windows.png`。 |
| 03 表 5.2 至 5.5 | `main_results_summary.csv` 按 C3、C1、C3 分别取对比与消融结果。表 5.4 用 `theta_sweep.csv` 筛选 C2 后按阈值对种子取均值。 |
| 03 图 5-1 和 5-2、九场景验收 | `policy_avg_score.png`、`policy_comm_balance.png` 对应原稿静态放置图。离散事件实验另输出 `grid_runs.csv`、`grid_summary.csv` 和 `grid_migration_count.png`。每任务最多迁移一次，计数可直接解释为迁移任务数。 |

01 默认读取仓库随附的三组 MNIST 出口预测、训练日志和计算耗时。重新训练并保存三份权重需安装 PyTorch 并能下载 MNIST，然后运行 `python reproduce.py --topic 01 --train --out retrained`。权重、对应预测和图表处在同一次运行目录下。墙钟耗时随机器变化。02 和 03 稿件中标有 `Suggested` 的数字为示例，答辩时请引用 CSV 实值。
