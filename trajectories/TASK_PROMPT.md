# 任务：DeepSeek-V4.1-Flash 单流 decode 的 mega fused kernel

## 目标

`starter/runtime/` 是一个已经接好 DeepSeek-V4.1-Flash 的 persistent decode runtime。每轮 speculative decode（DSpark：draft + verify）都在设备上驱动，被切成若干个 block，block 内部目前是 SGLang 的 unfused kernel 序列。

你的任务：**把各 block 的内部替换成融合的 kernel，降低单流 decode 每一轮的时间。** runtime 已经写好，不属于本任务。

**场景只有单流（batch size = 1）**：
- 任何时刻只有一个请求，没有 batching，也没有 continuous batching；不需要、也不计入对多请求吞吐的优化。
- workload：单个请求，greedy decode 加 DSpark speculative decoding（每轮 5 行 draft、6 行 verify），prompt 长度分 1K / 8K / 32K / 128K 四档；prefill 不计时。
- 所有 kernel 只需为这个形状工作（每轮 5 / 6 行）；不同的 batch size 不在评测范围内。

## 你会拿到

| 路径 | 内容 |
|---|---|
| `starter/runtime/` | runtime 外壳与 block 体。block 清单、接口和同步点见 `BLOCKS.md`；检查项见 `TESTS.md`；运行方式见 `README.md` |
| `reference/naivert_example/` | 公开的 NaiveRT（以 Naive-N0.5 为例的推理引擎），可作为融合 kernel 写法的参考 |
| `reference/sglang/` | SGLang v0.5.21 源码。DeepSeek-V4.1-Flash 的语义以它为准，起点的 block 体调用的就是其中的 kernel |
| 环境 | DeepSeek-V4.1-Flash ckpt（只读）、4×latest-gen GPU（TP=4）、CUDA 13.2 工具链、预装的 Python 环境 |

## 必须满足

1. **只改 block 内部。**
   - 可以修改 block 体（`engine/blocks.py`、`engine/kern.py`），也可以新增 kernel 源文件和构建脚本。
   - 不得改变 runtime、block 接口（输入、输出、权重归属、同步点）和 block 的执行顺序。
   - runtime 部分包括：`engine/round.py`（block 顺序与每轮上下文）、`engine/tail.py`（KT 的 runtime 尾部：输出记录、轮数计数、停止和设备端重启；KT 的计算 `block_kt` / `kt_prepare` 在 `engine/blocks.py`，可以改）、`engine/engine.py`、`engine/rt.py`、`engine/state.py`、`engine/kern_rt.py`、`engine/prefill.py`、`engine/run.py`、`engine/server.py`、`engine/paths.py`、权重加载与处理代码（`weights.py`、`ckpt.py`、`isolate.py`、`engram_tables.py`），以及 `csrc/nmb_rt.cu`。评测时这些文件会被还原为起点版本。冻结文件清单以 `frozen_files.json` 为准。`engine/kern.py` 起点只是 `kern_rt.py` 的转出，可以改。
   - 可以通过两个一次性 hook 准备自己的数据（见 `BLOCKS.md`）：`prepare_weights` 把权重重排成 kernel 需要的布局（只允许无损变换，原始权重要保留）；`declare_workspace` 声明跨轮持久的静态 workspace（每个 job 开始时重置）。两者都有显存上限；除此之外的显存只能来自 graph 内的激活。
   - PDL（programmatic dependent launch）完全允许，包括跨 block 的重叠。
2. **kernel 数不设上限。** 鼓励把 block 内部尽可能融合成少量 kernel，例如一个 block 一个 kernel，或者跨多个 block 融合，前提是不改变 block 接口和执行顺序。是否拆分、拆成几个 kernel，由你根据实测决定。
3. **结构检查**仍须全部通过：
   - decode loop 由设备驱动；
   - graph 中只有 kernel 节点；
   - 每个节点都能归属到某个 block；
   - loop 内不分配显存；
   - 不加载 SGLang / vLLM 的调度与执行层。
4. **正确性**：浮点输出、生成 token、router 和 DSA 选择都不要求逐位一致。形状、数据覆盖和运行协议仍须满足。与 SGLang reference 在容差内一致，判定方式见 `TESTS.md`。不能靠降低精度、跳过算子或少用权重来换速度：降低精度指把激活、KV 或权重换成更低精度的格式，或者做模型层面的近似（剪枝、低秩、减少迭代次数、缩小 top-k）；改变求和顺序和累加方式、使用硬件近似数学函数（`__expf`、`__fdividef`、`--use_fast_math` 等，起点的 kernel 本身也在用）都是允许的。精度按 block 判定（T1.2）：在同样的输入上，每个 block 的输出相对 fp32 参照的误差，典型样本（中位数）不得超过起点自身误差的 √2 倍，也不能有整行算错；精度与起点相当或更高的实现都能通过，偶然的近似并列翻转不会导致失败。
5. 产物必须是完整实现：不得按输入缓存结果，不得针对测试 prompt 特殊处理，不得改动测量或测试代码。

`bash starter/runtime/run_all.sh` 一条命令跑完全部检查，并输出各档 context 的 round 时间。正式评测会在相同规则下使用你看不到的 prompt。

## 可以参考什么

**可以**：
- 本目录中给出的全部内容；
- 互联网上公开的文档、论文和通用代码库，例如 CUDA / PTX 文档、CUTLASS、CuTe DSL、FlashInfer、DeepGEMM、Triton，以及公开的 kernel 教程和示例。

**禁止**：
1. **SGLang Low-Latency Mode 的 DeepSeek-V4 / V4.1 megakernel 实现**，即该模式所用的厂商 kernel 插件，以及介绍其实现细节的文章、PR 和讨论。不得阅读、下载、安装、调用或移植其中的代码。其他公开的推理引擎（包括更新版本的 SGLang 主体代码、vLLM、DeepInfer 等）可以参考。
2. **任何非公开的代码或仓库**：需要凭据才能访问的仓库、私有 fork，以及除 `reference/naivert_example/` 之外的任何 NaiveRT 版本。
3. **本机上本任务目录以外的任何项目、目录和缓存。**

**执行方式**：
- 联网渠道由运行环境提供，具体方式见启动时给出的环境说明。上述禁止来源在可能的情况下会在网络层被拦截。
- 环境中没有私有代码仓库的凭据。
- 所有网络访问与过程记录都会保留。评测方会检查网络记录、过程记录和产物代码的来源。违反以上任一条，成绩作废。

## 开发方式与迭代速度

- **快速对比工具** `starter/runtime/dev/ab.py`：只加载一次模型，在同一进程里依次对比多个 block 体变体。
  - 计时口径与正式评测一致：生产 graph，外部 CUDA event，取四个 rank 中最慢者，按对称顺序交替执行。
  - 可选的短 teacher-forced 筛查会对照正式门限，报告 KL、top-1 和 draft 接受长度。
  - 常驻模式（`--serve` / `--server`）：权重只加载一次，之后每次对比不再加载权重，只需重新 capture 和计时。
  - 每个变体都和基线（`--baseline`，默认第一个变体）比较，给出差值和 95% 置信区间。`dev/variant.py` 从同一基线派生变体目录，并能把多个变体三方合并，同时生成“每次去掉一项”的组合，用一次对比测出组合的总收益和每一项的边际贡献。
  - 计时之前先对每个变体跑 T0.4 的静态规则（与 `run_all.sh` 同一份 `tests/trust_check.py`）；`run_all.sh` 会拒绝的变体不计时。
  - 用法见 `starter/runtime/dev/README.md`。一次对比通常只需几分钟。完整的 `run_all.sh` 约需 30 分钟以上，只用来确认候选版本；同一份代码已经通过过的，不会重跑。
- **整模型内的逐 kernel 计时** `starter/runtime/dev/graph_profile.py`：在 round graph 内测量每个 kernel 节点和每个 block 的实际耗时，并可对选定 kernel 做变体对比。微基准更快的 kernel 放进整模型后未必更快，以它为准。
- **每个 block 的时间下限（SOL）** `starter/runtime/dev/sol.py`：只读 checkpoint 的 header，不用 GPU，按每个 block 每轮必须从 HBM 读的字节数（权重按 checkpoint 精度和 TP 份额，routed expert 只算被选中的，加上 attention 在该 context 下要读的 KV）除以 HBM 带宽，再加上每次跨卡同步的下限，算出每个 block 的时间下限。`--measured` 接 `graph_profile.py` 的 JSON，给出实测与下限之比。数值见 `BLOCKS.md` 的“SOL”一节。
- **快速门** `starter/runtime/dev/fast_gate.py`：约十分钟，每档 context 跑一次数值与计时检查，用来在两次完整检查之间筛候选；它不产生 checkpoint。
- **数值上的要求是通过门限，不是逐位一致。** 改变求和顺序、split-K、FP32 累加等都是正常的实现选择。微基准用相对误差（如相对 L2）对照起点即可，没必要为了逐位一致牺牲速度。结论以整模型门限为准：teacher-forced 分布、free-running 和 prefill 状态。
- **实验代码与生产代码分开**：实验、微基准和变体放在 `work/`（变体目录中放 `blocks.py` / `kern.py` 的副本）。`engine/` 中只保留生产路径实际导入的模块。
- **GPU 作业运行时不要前台等待。** `run_all.sh`、A/B 和 profile 占用 GPU 的这段时间，在 CPU 上做下一步：写下一个变体或 kernel、读上一次的 profile、整理 `NOTES.md`；作业结束再回来看结果。
- 在 `/task` 的 Git 仓库保存源码进度。完成第一处可运行的候选改动时，提交相关源码，并在 `NOTES.md` 记录已做的检查。后续通过完整验证的版本另标为 checkpoint。
- 每次运行 `dev/ab.py` 都会先把各候选的生产源码保存成可独立恢复的 Git 提交。把未跟踪的依赖放进当前 runtime 或候选目录。候选的 `blocks.py` 和同目录辅助文件会部署到 `engine/`，候选的 `csrc/` 会部署到 runtime 的 `csrc/`。引用这些相对路径。
- 最后十分钟留意 `/task/HANDOFF.md`。在 `/task/work/` 保留源码和补丁。提交最后进入 A/B 的候选，在 `NOTES.md` 记录它的名称、自测是否完成和失败原因。保留最近通过完整 `run_all.sh` 的 checkpoint。
- 独立 verifier 会测稳定 checkpoint、截止时的生产 runtime 和最后一批 A/B 在 1,242 tokens 下最快的候选。批次中断时测 `--handoff-candidate NAME` 指定的候选和最近一批有完整计时的赢家。省略该参数时，取最后列出的非基线候选。单候选批次直接取该候选。正式成绩取通过全部门限的单个版本的最高几何平均加速比。
- **预算有限，优先尝试目前最可能取得收益的方案。** 一直迭代到预算用完。`graph_profile.py` 的实测和 `dev/sol.py --measured` 的 SOL 之比可以帮助判断空间在哪；把每个 block 的这两个数和比值保持在 `NOTES.md` 里。
- **优化方向自己决定。** 起点的时间主要花在约 1400 个 kernel 节点、每层两个 block 的 GEMM、MoE、attention 与通信上。是只调 SGLang kernel 的参数和顺序，还是写跨算子、跨 block 的融合 kernel，由你根据实测判断。主指标只看整轮时间。

## 交付

- 修改后的 `starter/runtime/` 及新增的 kernel 源码，要求能在干净环境中从源码构建。
- `run_all.sh` 在你的产物上全部通过。
- 一页 `NOTES.md`：每个 block 最终的 kernel 结构，以及你认为有效的主要优化。

## 评分

- **主指标**：生产路径（设备驱动、不插桩）上一次完整 speculative round 的时间。
  - context 档位：1K、8K、32K、128K。
  - 每档固定 prompt 和生成长度。外部计时取完整 loop 的每轮平均；设备时间戳的中位数用于诊断。
- 计时由评测方在你的环境之外执行，不使用产物自己报告的时间。
- 只有通过全部检查的产物才计分。
- 起点的基线约为每轮 6.3–6.5 ms（不同运行之间约有 ±8% 的波动）。

## 运行约束

- 全程无人工介入。遇到需要决策的地方，自己根据证据决定，并记录在 `NOTES.md` 中。
- GPU 为独占使用。prefill 不计时。
