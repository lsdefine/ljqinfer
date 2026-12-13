# DeepSeek-V4.1-Flash · TP16 · MetaX C588 · W4A8

## 功能

- 沐曦 C588 单机 8 卡、16 个计算 die，TP16，DSpark Q6 推测解码。OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 均支持流式和非流式输出。
- 默认 32 个活跃槽位，超出时排队。预捕获 B1/2/4/8/12/16/24/32；当活跃行数不在这些档位时，选能容纳全部请求的最小图，空行不写回。例如 B17 使用一张 B24 图，不拆成 B16+B1。
- 默认单序列上限 1,048,576 token，热 KV 池 5,242,880 token，主存冷缓存预算 200 GiB，预填充分块 16,384 token。对应环境变量为 `LJQINFER_MAX_SEQ`、`LJQINFER_POOL_TOKENS`、`LJQINFER_COLD_BYTES`、`LJQINFER_CHUNK`。池容量由活跃请求共享，并非每个槽位独享。

## 构建与启动

使用 Linux x86-64、MACA 3.10.0、MPI 和匹配 MACA 的 Python 3.10 环境。脚本使用 `module load maca/3.10.0` 和 `maca/ompi`，需要 `mxcc`、C++ 编译器及 `mx-smi`。`config/wheels/` 仅提供离线安装的 fastokens、tokenizers、Pillow，不是完整 Python 环境。

启动前检查 [设备守护脚本](scripts/guard_c588.sh)：它限定验证主机 `pm-76280002`，并检查 8 卡空闲及运行期间设备可用性。迁移到同型节点时需核对主机名、16 die 可见性和卡间拓扑，按实际环境配置，不能直接照搬节点名。`server/server.py` 中的 `devkey` 是示例值，开放访问前请更换。

在本实例目录中，使用干净的本地 `build/` 构建。模型权重和 `tokenizer.json` 由 `MODEL_ROOT` 提供，不随仓库分发。

```bash
export MODEL_ROOT="$HOME/models/DeepSeek-V4.1-Flash-1017-w4a8-Ascend"
export PYTHON="$HOME/py310_maca/bin/python3"
bash scripts/build.sh
bash scripts/serve.sh start
bash scripts/serve.sh status
curl -fsS http://127.0.0.1:8000/health
```

引擎先在本机 62001 就绪，随后启动 8000 前端。原生库清单在 `build/native.sha256`，日志默认在 `logs/`，可由 `LJQINFER_LOG_DIR` 指定。停止服务使用 `bash scripts/serve.sh stop`。

## 单机验收（c7a52ed）

温度 1，预填充每项 6 次，取中位数。首 token 从本机策略 RPC 发起计时，不含文本分词与外部 HTTP 网络。

| 输入 | 模型预填充 | 首 token |
|:---|---:|---:|
| 16,384 token 冷预填充 | 785.33 ms（约 20,863 token/s） | 802.79 ms |
| 65,536 token 命中，追加 64 | 163.01 ms | 222.78 ms |

命中 65,536 token 后追加 64，最多生成 192 token。下表按提交并发分组，取各请求 `model_step_host_ms` 的中位数，扣除控制时间，含动态进出批和尾批；不是固定图宽的内核计时，也不是输出 token/s。

| 并发 | B1 | B4 | B5 | B6 | B7 | B8 | B32 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| ms/step | 14.95 | 18.63 | 24.21 | 24.48 | 24.53 | 24.89 | 57.93 |

已覆盖活跃宽度 1～32、72 路混合排队、取消、非法 ID 后恢复、双协议、百万 token 前缀复用。17 路订单号测试全部正确；13 题双温度短问答 24/26，不代表精度等价。追加 9 轮负载中设备显存合计稳定，rank 0 主机 RSS 上升约 324 MiB，未做长期泄漏归因。

## 来源

引擎源提交 `c7a52ed3a379329041d02a98745c1d961adac297`。除本说明和新增的 [GIT_HISTORY.md](GIT_HISTORY.md)（230 条开发提交消息）外，文件内容及 Git 权限与源提交一致。第三方依赖遵循各自许可证。构建产物、模型权重、运行缓存与日志不在归档内。
