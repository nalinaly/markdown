# 本机实测：2026-12-03

**原版 arch35 kernel 已在 A5 上运行并通过数值验证。** CANN profiler 的 kernel 平均耗时为 **5.509 µs**。这是一个小规模固定配置的结果，不是版本优化对比。

配置：FP16 / BNSD，`B=1, N=8, Sq=Skv=128, D=128`，无 mask、dropout、PSE、RoPE。上游提交 `368187bcd453c442d5c752ac4f79d59da28fed18`，CANN 9.3.0，AArch64 / GCC 12.3.1。

## 验证与采样

- 冒烟任务：`task_20261203_164326_47367018090`，自动分配设备 **7**。
- 正式测量：`task_20261203_165426_11829848348`，自动分配设备 **5**，SoC **Ascend950DT_9581**，32 Cube / 64 Vector 核。
- 使用工作区 `performance-task-submit.conf`，未固定卡号；下列各测量方式在同一次设备分配中完成。
- 单次、连续提交和 profiler 三组分别预热 5 次，再采样 20 次。连续提交每个采样包含 100 次 kernel；其余每个采样一次。每个采样结束后校验输出，校验不计入测量区间。
- 随机输入最大绝对误差 **8.7753e-5**，RMSE **1.3236e-5**；`Q=0` 时输出等于 `mean(V)` 的额外检查也通过，最大绝对误差 **3.9518e-5**。
- 原版 Host tiling 返回：key `2328361009230643760`、**16 blocks**、**1,496 B tiling**、**16 MiB workspace**。原始 tiling 与 kernel 源码均通过逐文件哈希校验。

## 耗时

| 计时范围 | 均值 | 最小～最大 | 说明 |
|---|---:|---:|---|
| profiler kernel task | **5.509 µs** | 5.405～5.782 µs | 从 25 条 kernel 记录中排除前 5 条预热；独立开启 profiling |
| 单次 kernel 的 ACL event 区间 | 15.962 µs | 10.118～23.783 µs | 包含流内启动间隔，不能当作纯 kernel 指令耗时 |
| 连续 100 次的 ACL event 区间 ÷100 | 5.212 µs/次 | 5.179～5.237 µs/次 | 重复使用相同输入，代表连续提交时的平均间隔 |
| 单次提交至 Host 同步完成 | 396.086 µs | — | 包含 event API 和 Host 等待，不含输入传输及校验 |
| 连续 100 次的 Host 耗时 ÷100 | 7.383 µs/次 | — | 同上，摊到每次提交 |

正式单次测量进程的一次 Host tiling 准备耗时为 203.59 µs，包含平台信息和 context 构造；该数值不是重复测量的均值。以上计时不包含 H2D 输入准备，也不代表应用端到端延迟。Profiler 与未开启 profiling 的测量分别保留，不能混在一起求均值。

## 简要分析

1. **这个小算子的提交与同步开销明显。** 单次 event 区间约 16 µs，而 profiler kernel 约 5.5 µs；连续提交的平均间隔接近 kernel 时间。差异主要说明计时边界和提交方式不同，不能解释为算法加速。
2. **当前图没有用满全部核。** 官方 tiling 选择 `S1=64, S2=128, D=128`，8 个 head 各分两块，共 16 个 Cube block，对应 32 个 Vector block；设备容量为 32/64。Profiler 的 Block Num / Mix Block Num 与之吻合。
3. **PMU 显示小任务中 scalar 部分占比较高。** 20 次记录的 AIC MAC 平均活跃时间约 0.490 µs、比率 9.52%；AIC scalar 约 3.343 µs、64.82%；AIV vector 约 0.575 µs、12.69%；AIV scalar 约 3.082 µs、67.99%。各流水线可以重叠，这些比率不能相加。当前矩阵规模小、单块工作量有限，不能据此推断大 shape 的吞吐。

两次矩阵乘法合计约 **0.0671 GFLOP**，除以 profiler kernel 均值约为 **12.18 TFLOP/s**；这只是按数学操作量折算的吞吐，未计 softmax，也不是设备峰值利用率。

## 原始数据与复现

原始读数、25 条 profiler 记录、输入哈希及构建文件哈希在 [results/2026-12-03](results/2026-12-03/)。`op_summary.csv` 前 5 条为预热，后 20 条为本表采样。

```bash
# 编译并准备输入后，普通测量：
task-submit --device auto --device-num 1 --run './run.sh'

# 同一个程序连续提交，每次取 100 次平均间隔：
task-submit --device auto --device-num 1 --run 'source /usr/local/Ascend/cann/set_env.sh && ./build/fa_run --device "$TASK_DEVICE" --input build/input/random --output outputs/batch --warmup 5 --samples 20 --repeats 100'

# 可选：CANN msprof；使用具备 CANN profiler 依赖的 Python 环境。
task-submit --device auto --device-num 1 --run 'source /usr/local/Ascend/cann/set_env.sh && msprof --application="bash ./run.sh outputs/profile-run" --output=outputs/profile --aic-metrics=PipeUtilization --task-time=on'
```

本次最初离线编译使用的 `Ascend950PR_9599` 与实际 `Ascend950DT_9581` 均产生相同的 tiling 原始字节和模板参数，已逐字节核验；运行时始终使用实际设备重新计算的 tiling。工程默认值已设为实测设备型号。
