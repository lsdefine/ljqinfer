# DeepSeek-V4.1-Flash · TP8 · Ascend 910B3 · W4A8

## 功能

- B1～B8 动态批处理、DSpark Q6 推测解码。
- 引擎容量配置 1M token，API 长度上限 512K；NPU KV 池 1,572,864 token。
- 主存前缀缓存 50 GiB，环境变量 `LJQINFER_COLD_BYTES` 可调。
- 新 prefill 超过 128K 时，等待当前 decode 批次完成后上车。
- OpenAI `/v1/chat/completions`、Anthropic `/v1/messages`，支持普通和流式输出。
- 图片使用 base64 Data URL。
- 含图请求与纯文本请求共用主存前缀缓存。按预处理后的图片内容和布局识别图片；替换图片时可复用此前的相同前缀。重放窗口内的图片仍参与视觉编码。
- 模型名 `deepseek-v41-flash`，默认 API key：`devkey`。
- 未传 `temperature`（或传 `null`）默认 `1`；显式 `0` 保留贪心，显式 `1` 启用采样，支持 `top_p`（例如0.95）；`top_p=1` 为全分布采样。

## 运行

环境：Linux/aarch64、8×910B3、CANN、PyTorch/torch_npu，准备模型权重与算子构建产物。

源部署路径 `/data/ljqinfer_dsv41f_tp8`，模型路径 `/data/models/DeepSeek-V4.1-Flash`。
使用 `/data/apps/ascend-cann9/bin/python` 所在虚拟环境，按 `model/prefill_build.py`、`ops/decode/build.sh` 准备构建。

引擎同时支持**单机（P/D 合一）**与**PD 分离**两种形态，由启动脚本选择，互不干扰。

单机：

```bash
LJQ_TQE=1 bash scripts/serve.sh start
bash scripts/serve.sh status
```

PD 分离（1P1D 起步，协议上支持多 P 多 D）：角色、地址与前端端口全部由 `config/cluster.json` 声明，参与的每台机器各放一份（节点本地盘不共享）。**先起 decode，再起 prefill 与前端**，因为 prefill 需要 decode 的带外握手端口已在监听。

```bash
# decode 节点
bash scripts/serve_pd.sh start decode
# prefill 节点（同机启动 API 前端）
bash scripts/serve_pd.sh start prefill
bash scripts/serve_pd.sh status
```

API 端口 `8000`（front 监听 `0.0.0.0`），引擎 RPC `127.0.0.1:62001`；日志位于 `/data/logs/`。
PD 形态下 `GET /nodes` 返回在线名册与每个 decode 节点的实时空闲槽位，decode 侧通过 `POST /beat` 心跳上报。

## 单机解码修复（44bd3e8）

并发请求动态进出，活跃行数落在 1、2、4、8 档之间时，使用能容纳全部请求的最小图，空行不写回。B5～B7 只回放一次 B8，不再递归拆批。

910B3 TP8 单机，温度 1。预填充各 6 次，取中位数。首 token 从本机策略 RPC 发起计时，不含文本分词与外部 HTTP 网络。

| 输入 | 模型预填充 | 首 token |
|:---|---:|---:|
| 8,192 token 冷预填充 | 937.99 ms（约 8,734 token/s） | 977.47 ms |
| 65,536 token 命中，追加 64 | 330.60 ms | 429.02 ms |

命中 65,536 token 后追加 64，最多生成 192 token。按提交并发分组，取各请求 `model_step_host_ms` 的中位数，含动态进出批和尾批，不是固定图宽计时。

| 并发 | B1 | B4 | B5 | B6 | B7 | B8 |
|:---|---:|---:|---:|---:|---:|---:|
| 修复后 ms/step | 34.38 | 58.89 | 67.31 | 72.50 | 77.79 | 78.19 |

跨重启对照：B5 91.05 → 67.31、B6 105.60 → 72.50、B7 115.23 → 77.79 ms；补位混批 36/36 单号提取正确。未重测 PD 集群。下列早期数据保留原测试口径。

## 历史优化与验证

- Prefill 按算子语义模块化；索引评分与 Top512 使用 CANN LightningIndexer。
- A2-3 TP8，131,072 tokens / 16×8192 chunk：2轮预热、4轮稳态中位 **15.053秒 / 8,707 tok/s**；八卡零分配重试。不含 CED、decode、TTFT。
- 8000服务实测131,029输入token：prefill **15.064秒 / 8,698 tok/s**，TTFT **15.987秒**。
- 5分钟服务观察59次主动请求全部成功；16项索引边界回归、6项完整生成语义用例通过。此结论不等于与旧实现logits逐位一致。
- 部署必须使用本机 CANN 9.0.1 + torch/torch_npu 2.10 环境；同步源码同时更新匹配的 AscendC 产物（本轮 `ops/kernels/libhc.so` 已变化）。主机JIT桥接扩展由新源码在本机重建；不拷贝权重/GMM缓存。

## 历史发布（bbf4569）· PD 分离

2026-11-28：在不改动单机路径的前提下补齐 P/D 解耦，源提交 `bbf4569`。

- **带外握手** `strategy/oob.py`：P 与 D 不再绑进同一个 torch world，改为 `HcclGetRootInfo` + `HcclCommInitRootInfo` 建立两方通信域，独立 stream 收发，按字节传输。节点可各自启停。
- **异步交接** `strategy/handoff.py`：双线程而非多线程——主线程只管计算，发送线程排队投递 KV 闭包，避免 P 算下一条时把已完成闭包压在集合通信上。
- **注册式总控** `strategy/registry.py`、`strategy/beacon.py`：front 持有名册，decode 节点心跳上报存活与空闲槽位；心跳在后台线程，decode 主循环只做一次整数赋值。
- **入场背压**：decode 侧上车检查覆盖槽位与 KV 页预算两项，任一不足即拒收，P 持有闭包等待，并在继续下一条 prefill 前判断是否仍有空间。拒收是正常流控，不是错误。

实测口径（1P1D，A2 两机，8 槽/节点）：

| 项目 | 实测 |
|---|---|
| TTFT（14 条真实请求，min/中位/max） | 0.397 / 0.485 / 0.854 秒 |
| decode 吞吐（中位，含 MTP） | 119 tok/s，MTP 接受 3.02 token/步 |
| PD 交接耗时 | P 侧 send 0.013~0.016 秒；D 侧 arrive 0.029~0.040 秒（闭包 0.75~24 MB） |
| prefill 背压停等、队列等待 | 累计 0.000 秒 |

- 上表来自一次连续真实使用观测（含多轮对话，前缀缓存命中 0.84~0.99），batch 恒为 1，不等同于独占重复基准或长期稳定性保证。
- 1P1D 相对两台单机各自服务的并行吞吐约 0.49×，经定因为槽位比（PD 配置每节点 8 槽 vs 单机 16 槽）而非传输开销；`POOL_TOKENS` 显式传入，池大小与 `SLOTS` 无关。
- 该形态是接口化的：只要协议一致，可换接不同并行度的 decode 节点（如 EP16）；当前实现与权重布局仍按 TP8 校验，跨并行度接入未做验证。

## 历史发布（7dfd7d4）

2026-10-14：A2-1、A2-2、A2-3统一来源 `7dfd7d4`，API均使用8000。三机165项来源文件SHA256全部一致；A2-1/A2-2在本机重编sampling、norm、attention三份AscendC库后重启加载，旧文件留有回滚备份。

- 包含低开销top-p、decode资源生命周期整理和FP16投影消费者融合；官方CANN GMM保持不变，BF16舍入语义保留。
- 每机8次真实API验收通过（合计24次）：temperature=1、top_p=0.95，OpenAI/Anthropic普通与流式各一次，以及四路并发生成。
- A2-3此前整步对照：36k平均33.074→32.832ms，131k平均33.856→33.385ms。每组4轮非预热样本，仅代表该次对照；本次跨机发布未重做长上下文性能基准。
- 回归、统计口径及边界见 `reports/decode_half_consumers.md`、`.json`；部署备份和API证据位于各机 `/data/workspace/release_7dfd7d4/`（A2-3仅含发布验收）。

## 历史部署（1f05dd3）

A2-2 的冷缓存改动已纳入来源提交 `1f05dd3`：缓存核心与 Torch 适配层分离，修复前缀分支对祖先存储的淘汰约束，完善异步读写等待和容量异常分类；50 GiB 默认容量不变。默认温度继续为1，API端口保持8000。 A2-3与A2-1均已重启加载并通过5项核心契约回归、缓存回归、8K共享前缀分支命中、四路并发及双协议普通/流式验收；A2-2保留原运行实例，三机五个迁移文件逐字节一致。此前 `3200fb4` 同步的154项源码、43项运行产物（合计195个唯一路径）已通过哈希核验，旧实例保留备份。

本版包含 decode HC/KV 融合核及软思考预算。启用思考但未显式指定预算时，默认取有效输出上限的90%；软偏置仅在预算末段生效，不是严格token截断。两机均通过7项预算单测、请求拒绝与恢复回归、四路不同预算混批（实际进入B4）、双协议及流式验收，启动与验收日志未见异常。此次为功能验收，不代表重新完成旧版长上下文测速或长期稳定性测试。构建/部署须同步匹配的 `libdecode_hc_finish.so`、`libdecode_kv_prepare.so` 和 `libdecode_window.so` 等运行产物。

## 历史部署验收（84ecd2c）

两机当时部署同一来源提交 `84ecd2c`，141项源码与41项运行产物逐文件SHA256一致；旧实例完整保留，可回滚。各持续约308秒、66次请求全部成功，包含8k/36k/128k检索以及B1/B2/B4混合流式/非流式请求；各27次health全部200，八个rank与前端持续存活，未见异常堆栈、OOM或HTTP 5xx。

| 实例 | 约36kprefill | 约128kprefill | 约128k吞吐 |
|---|---:|---:|---:|
| A2-1 | 4.131秒 | 15.002秒 | 8,734 tok/s |
| A2-2 | 4.142秒 | 15.072秒 | 8,693 tok/s |

以上为单次真实API性能观测，不等同于重复独占基准或长期稳定性保证。归档仅保留脱敏API_KEY，其他来源源码逐字节一致；不包含运行.so和模型缓存。

## 来源

单机引擎更新至 `9bf4cbb`，保留归档仓统一的 CPU 冷缓存组件和示例 `devkey`；部署前请更换。
速度见[主 README](../README.md)（单机验收与历史服务日志分列），578 条开发提交消息见 [GIT_HISTORY.md](GIT_HISTORY.md)。
归档不含 `.git`、模型权重、`.so` 与运行日志；`config/cluster.json` 与部分自检脚本保留了开发内网地址作为配置范例，部署时按实际改写。
