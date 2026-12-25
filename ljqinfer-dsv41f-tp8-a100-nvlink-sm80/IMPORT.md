# DSV41F 导入说明

来自 A100 TP8 开发仓；公开版已移除部署路径和默认密钥。
源提交：`fe1c1e20304328ff20672eb17a789f5702b10da4`。

DeepSeek-V4.1-Flash，8×A100 NVLink，EP8/TP8，FP8 / FP4 混合权重，DSpark 推测解码。部署与性能见 `README.md`，图像输入见 `IMAGE_SUPPORT.md`。

## 旧仓源码依赖（已核验，不重复打包）

`ops/decode/v4k.py` 默认使用本汇总仓相邻的 DSV4F-0731 实例。
独立部署请设置 `DSV4_OPS_DIR` 指向该实例的 `ops` 目录。
所借用文件为：

- `dsv4_wgemm.cu`、`prefill_moe_cutlass_gemm.cu`、`sparse_attn_paged.cu`
- `paged_io.cu`、`compressor_tail.cu`、`index_score.cu`、`peer_ar_ipc.cu`
- `prefill_moe_cutlass_gemm.h`
- `third_party/cutlass/include/` 与 `third_party/cutlass/LICENSE`

上述 **811 个文件**与本汇总仓 `../ljqinfer-dsv4f-0731-tp8-a100-nvlink-sm80/ops/` 逐个 SHA256 完全一致。旧仓源提交为 `9e19d0471c3ffc4f8d0eea78422e29aba080642d`；清单见 `V4_DEPENDENCIES.json`（路径相对于旧仓 `ops/`）。

构建前确保对应 `ops/.build` 目录可写。
**仅复制本实例目录而不提供旧仓依赖，无法完整构建 decode。**

## 部署前提

- 设置 `DSV41F_WEIGHTS`、`DSV41F_RANK_CACHE` 和 `OPENAI_API_KEY`，另行准备权重和 tokenizer。
- Python 依赖参见 `pyproject.toml`，输入分词另需 `fastokens`（node09 使用 0.3.7），首次构建需 CUDA toolkit，环境须匹配 A100 / PyTorch。
- TP8 worker 为 `strategy.decode_worker`（torchrun），HTTP 入口为 `server.server`；默认 RPC 62001 / HTTP 8000。不要与 GLM53 或现有 worker 争用 GPU / 端口。
- 图像样例与限制见 `IMAGE_SUPPORT.md`；外网部署前配置鉴权。

## 归档与验证边界

- 公开版包含源提交的 1020 个已追踪文件，保留执行位；调整了部署配置、测试客户端和文档，不是逐字节镜像。
- `GIT_HISTORY.md` 保留 281 条脱敏提交说明；`IMPORT_MANIFEST.json` 记录来源版本及公开文件的 SHA256 / Git 模式。
- 不含模型权重、编译产物、运行日志及未追踪实验目录；历史外部实验材料不属于本次快照。
- 归档时核对源码、执行位、172 个 Python 文件语法和 811 个旧仓依赖。`fe1c1e2` 仅整理实验文件，推理代码同 `8ab74ea`；node09 使用 `start_tp8_service.sh`，实测 `deepseek-flash-hh` 请求返回 HTTP 200。
- 该版本支持逐批 B1–16 图；`8ab74ea` 的五档解码对照及 128K 热态结果见提交历史。本次未复测 1M 极限负载或做长稳验收。
- 历史性能数字不视为当前快照的重新验收；这是机器专用源码快照，不是免配置安装包。
