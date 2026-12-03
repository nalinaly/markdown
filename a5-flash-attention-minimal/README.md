# A5 FlashAttention 最小运行工程

从 [CANN ops-transformer](https://gitcode.com/cann/ops-transformer/tree/368187bcd453c442d5c752ac4f79d59da28fed18/attention/flash_attention_score) 提取 `arch35` 的 **原版 Host tiling 与 kernel**，只增加上下文构造、编译和启动封装。上游文件不作修改，构建前逐文件校验 SHA256。无需构建完整 ops-transformer，无 Simpler/PyPTO 依赖，不调用 `aclnnFlashAttentionScore`。

首版只验证一个配置：FP16，BNSD，`B=1, N=8, Sq=Skv=128, D=128`；缩放为 `1/sqrt(128)`，无 mask、dropout、PSE、RoPE。输入和参考结果在占卡前生成。

## 编译与运行

环境：Linux、CANN 9.3.0、支持 C++17 的编译器、CMake ≥3.20、Python + NumPy。当前编译目标是 A5/dav-3510。

```bash
cd a5-flash-attention-minimal
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
FA_PYTHON=.venv/bin/python ./build.sh

# 共享机：自动分配一张卡，run.sh 使用并校验 TASK_DEVICE。
export TASKQUEUE_DEVICE_CONF=/path/to/performance-task-submit.conf
task-submit --device auto --device-num 1 --run './run.sh'
cat outputs/latest/result.json
```

工具链不在默认位置时指定 `CANN_ROOT`；需要其他 A5 型号配置时通过 `FA_SOC` 传给构建。运行时读取实际 SoC，重新调用原版 tiling；若返回的 key 与编译版本不匹配，会报错而不会错误下发。

在自有设备、不使用 TaskQueue 的环境，执行器也可直接接收设备参数：

```bash
source /usr/local/Ascend/cann/set_env.sh
./build/fa_run --device DEVICE_ID --input build/input/random --output outputs/manual
```

默认预热 5 次、计时 20 次。每次计时结束后，与由 **已量化的 FP16 输入**计算出的 NumPy FP64 参考结果比较；容差为 `atol=0.002, rtol=0.002`。失败返回非零退出码。

## 调用链

1. `src/tiling_adapter.cpp` 用 CANN 的 `OpTilingParseContextBuilder`、`OpTilingContextBuilder` 构造输入、输出和属性，直接调用本工程编译的上游 `TilingPrepareForFlashAttentionScore` 与 `TilingFlashAttentionScore`。
2. 构建辅助程序 `fa_tiling` 输出官方 tiling 原始字节、workspace、blockDim、tiling key。根据上游模板声明解码 key，并用官方编码函数回校验，生成唯一需要编译的模板实例。
3. `src/kernel.cpp` 包含原版 `flash_attention_score_apt.cpp`，调用原版 `flash_attention_score_regbase`。封装只提供可选空参数、workspace 上下文、原来的 MIX 1:2 元数据和 `<<<>>>` 启动入口。
4. `src/main.cpp` 分配内存、传输输入/tiling、直接启动 kernel、校验输出并保存计时。

原算子包编译器提供的 dtype 宏、tiling 读取辅助和 kernel 类型声明，需要在 standalone ASC 入口补齐。`include/generated_tiling_load.h` 由 CANN 自带的生成器产生，只负责读取 tiling 字节，不包含 tiling 决策。生成器版本和哈希见 `vendor/cann-generated.json`；普通编译不需要导入 TBE Python。

## 输出和计时口径

- `build/tiling/`：官方离线 tiling、模板参数、数据形状。
- `outputs/latest/result.json`：实际设备、SoC、blockDim、workspace、数值误差和全部原始计时。
- `event_us_per_launch`：设备流上前后两个 ACL event 的间隔；包含这段流内的启动间隔，不能直接当作纯 kernel 指令耗时。
- `host_us_per_launch`：Host 提交 event/kernel 至同步完成的耗时；不含输入传输、tiling 准备和数值校验。
- `host_tiling_us`：本进程的一次 Host tiling 准备耗时，包含平台信息和 context 构造。

`--repeats N` 可在一个 event 区间中连续提交 N 次 kernel，再除以 N；用于观察提交开销对结果的影响。实测结果和分析见 `PERFORMANCE.md`。

## 来源

上游固定提交：`368187bcd453c442d5c752ac4f79d59da28fed18`。只保留所需源码及头文件依赖，完整列表见 `vendor/upstream.json`。上游版权声明及 [CANN Open Software License 2.0](vendor/ops-transformer/LICENSE) 保持原样。
