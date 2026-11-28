# PD 传输性能测量（第一步）结论

## 测得的硬数据
| 项目 | 实测 |
|---|---|
| 闭包大小斜率 | **3200 B/token/卡**（305tok=6.66MB … 17859tok=62.8MB，57 tensors） |
| 1M 上下文推算 | 约 3.2 GB/卡（TP8 全行 ~25.6GB） |
| 闭包打包 | pack_plan 已生效，PACK_LIMIT=256MB，整条闭包仅 3 次 dist.send（非碎片化） |
| 真实搬运入队 | 62.8MB / **5 ms** ≈ 12 GB/s |
| KV 页安装 install | **13~16 ms** |
| ctrl 头广播 | **0.000 s** |
| 端到端 adopt total | **0.41 ~ 0.62 s** |
| 未被上述覆盖的残差 | **0.19 ~ 0.33 s**（P 侧同时也有 0.18~0.28s 的同量级残差） |
| 首请求 wire | 0.50~0.53 s = HCCL 建链冷启动（一次性，可预热消除） |

原始样本（埋点 `[pd] send` / `[pd] arrive`）：

| rid | tokens | bytes/卡 | D侧wire | install | ctrl | total | 残差 |
|---|---|---|---|---|---|---|---|
| 0 | 801 | 8.2MB | 0.532 | 0.012 | 0.001 | 0.627 | 冷启动 |
| 1 | 11277 | 41.8MB | 0.217 | 0.014 | 0.000 | 0.422 | 0.19 |
| 2 | 11277 | 41.8MB | 0.179 | 0.013 | 0.000 | 0.413 | 0.22 |
| 3 | 17859 | 62.8MB | 0.274 | 0.016 | 0.000 | 0.620 | 0.33 |
| 4 | 17859 | 62.8MB | 0.226 | 0.015 | 0.000 | 0.508 | 0.27 |

## 链路能力基线（bench_d2d / PoC）
- 57×120KB 碎片：0.63 GB/s per rank（聚合 5.07 GB/s）
- 单块 6.8MB：9.96 GB/s per rank
- 单块 256MB：15.6 GB/s per rank（**聚合 125 GB/s**）
- 独立域 PoC（poc_hccl_p2p.py，无 torchrun）：256MB=21.15 GB/s，2GB=21.81 GB/s，md5 一致

## 结论（与原假设相反）
0.4~0.6s 的 adopt 停顿**不是**带宽不足、**不是**碎片化、**不是**KV 页安装、**不是**控制头广播。
P 侧与 D 侧各自残留 0.2~0.3s 且量级对称 → 停顿几乎全部是 **P↔D 控制面握手 + 两侧调度循环对齐的互等**：
D 发 ready 后 post recv 干等，P 必须走完自己的调度循环才响应，最后仅用 5ms 把 62MB 推完。

## 优化方向（据此修正）
1. **握手异步化/流水化**：让 P 不必走完整个调度循环才响应 ready（预期收益 0.2~0.3s，最大项）。
2. **启动期预热建链**：消除首请求 0.5s 冷启动。
3. 带宽/分层流式传输**不必做**：传输只占 5ms，优化空间几乎为零。

## 未完成
- PD vs 单机同条件对照（TTFT/TPS）——需停 PD 起单机模式。


## Step 1 结果：控制面脱离 torch world（TcpLink）

`Link`(gloo process group) → `TcpLink`(socket, JSON + 8B length header)，接口不变
（send/recv/poll/route/failure），`drive_prefill` / `serve_decode` 零改动。

同条件对照（ptok=17859，62.8MB/卡）：

| 指标 | 旧 gloo Link | 新 TcpLink |
|---|---|---|
| arrive total | 0.620 / 0.508 | **0.432 / 0.456** |
| wire | 0.274 / 0.226 | 0.234 / 0.260 |
| install | 0.016 / 0.015 | 0.015 / 0.014 |
| **残差（互等）** | **0.33 / 0.27** | **0.18 / 0.18** |

残差降约 40%。原因：gloo send/recv 要求对端进入 collective 才能完成，TCP 异步。
这同时是动态 PD 的前提——`new_group` 只能在静态 world 内建，动态节点无法参与。

踩坑：`socket.create_connection(timeout=10)` 的超时会持久留在 socket 上，
空闲控制面的 `recv()` 10s 后抛 TimeoutError 被误判为断链 → rank0 退出、其余 rank
gloo 次生崩溃。建链后必须 `settimeout(None)`。

剩余 0.18s 定位：P 侧 `send seconds=0.24` 但 `wire=0.005`，即卡在引擎 command 的
8 卡 collective 分发 —— 由 Step 2（数据面带外 HCCL 域）拆除。

## Step 2 测量：停顿不在传输，而在"等对端进入配对"

埋点细分到 send_closure 内部与 command 的 broadcast 分量后，0.2s 的归属被唯一确定。

同条件样本（AGENT.md 填充，ptok=17859，62.83MB/卡，57 leaves，1 group）：

    [pd] send rid=3 seconds=0.237 bytes=62832128 skel=6355 wire=0.005 ctrl=0.000
    [pd] sendseg  flat=0.000 head=0.001 pack=0.003 wire=0.000
    [pd] arrive rid=3 total=0.419 wire=0.231 install=0.015 ctrl=0.000

逐段排除：

* `ctrl=0.000` —— command 的 broadcast hdr 不是瓶颈（8 卡命令对齐假说否定）。
* `flat/head/pack` 合计 4ms —— 62.8MB 拼包只花 3ms（拼包/碎片化假说否定）。
* `wire=0.005` —— 62.8MB 入队约 12GB/s（带宽假说否定；且 41.77MB 与 62.83MB
  耗时同为 0.22s，与字节量无关，纯带宽受限不可能如此）。

0.23s 落在唯一剩余位置。`ts` 取在收到 peer 的 `ready` 之后，故它不含等待
对端授予槽位；它整个在 `eng.command(OP_SEND)` 之内。而 D 侧日志同时显示：

    [pd] slow step rows=1 seconds=0.206 control=0.123
    [pd] slow step rows=1 seconds=0.200 control=0.166

D 侧 decode step 内有 0.12~0.17s 花在 control，即它在 step 的间隙里执行
OP_RECV。HCCL 的 send 要与对端 recv 配对才能推进，所以 P 侧 send 实际是在
等 D 侧走到 step 边界；P 侧 0.23 与 D 侧 wire 0.231 两边对称，是同一次等待
的两端读数。

结论：闭包搬运本身是 4~5ms 量级，PD 的停顿几乎全部是**接收方被 decode
step 循环挡住**。优化靶子因此不是发送路径，而是把接收从 step 循环中解放：
独立 HCCL 通信域 + 独立 stream + 旁路线程。带外域在这里不是"更快的管子"，
它是让旁路接收成为可能的前提——在 torch 的 collective 上起旁路线程收发会
与主循环的 collective 互相死锁。

## Step 2 实现：带外两方域实测 20.4 GB/s

`strategy/oob.py` 给出 `OobPair`：一方 `HcclGetRootInfo` 铸出 4108 字节根信息，经控制面
送到对端，两端各自 `HcclCommInitRootInfo(2, info, rank)` 建起只属于这两个 rank 的通信域。
收发按 INT8 字节计数，故闭包里任何 dtype 都能原样过河；域自带一条 `torch.npu.Stream`，
流量不再排在计算流后面。

跨机自检（`scripts/oob_selfcheck.py`，A23 发 / A22 收，64MB，各 5 轮）：

| 轮次 | queued | done | 带宽 |
|---|---|---|---|
| 0 | 0.216s | 0.219s | 0.29 GB/s |
| 1-4 | 0.0002s | 0.0031s | **20.3-20.5 GB/s** |

两端 md5 同为 `c0703d03a95a3a82d9d7a885afcbf075`，`match=True`。

对照同尺寸的现网搬运：62.8MB 闭包今日耗 0.23s，而带外域搬 64MB 只需 3.1ms，相差约 70 倍。
差距不在链路，而在共享 world 的齐步成本——这正是前一节测量指向的结论。

三条实现约束由此确定：

* `init_s=2.8s`：建域昂贵，必须在启动期预建并常驻，不可按请求建。
* 首轮 0.22s、此后 3ms：首次传输要建链预热，启动期应打一发空包。
* 域必须建在引擎进程内、复用其 device context。另起进程抢同一张卡会触发
  `HcclCommInitRootInfo=7` 与 `Device[0] fault / HDC disconnect`。

---

## 第三步：带外域接管数据面（2026-11-27 复测，推翻本文前述结论）

本文上一节断言「单次 handoff 的 0.23s 是 8 卡集合齐步的固定开销，与字节数无关」。
该结论**错了**，错在只在 D 侧量了一个包含等待的区间。带外域接管数据面后分段重测，
P 侧与 D 侧对照给出了真实构成：

| 位置 | 口径 | 旧（dist + 全局 world） | 新（带外 2 方域） |
|---|---|---|---|
| P `sendseg wire` | 62.8MB 实际搬运 | — | **0.003s（≈20GB/s）** |
| P `send_closure` | 骨架+分段+搬运 | — | 0.008-0.010s |
| P `send_row` | 一次 handoff 全程 | 0.214-0.241s | **0.020s** |
| D `arrive wire` | 收齐闭包 | 0.212-0.252s | 0.013-0.022s |
| D `arrive total` | 收齐+落位+回执 | 0.387-0.452s | **0.032-0.035s** |
| 端到端 | 60000 chars / 17859 tok | 1.74s / 1.06s | 1.20s / **0.61s** |

两处发现，次序很重要：

1. **搬运从来不是瓶颈，但旧路径也不是在齐步。** 带外域把 62.8MB 搬完只要 3ms，
   与离线自检（64MB=3.1ms）一致；D 侧看到的 0.22s 绝大部分是在**等 P 侧还没发**。
2. **真正的 0.2s 是校验本身。** `transfer.fingerprint()` 为了证明「落地的就是发出的」，
   对 57 个 leaf 全量 device→host 拷贝再 md5，两端各做一次。它守护的传输只要 3ms，
   证明却贵了七十倍。现由 `transfer.VERIFY_DIGESTS = False` 收起，bring-up 时一个
   常量即可打开；`marks` 此前并无任何断言或比对消费它，关闭不改变任何判断。

8.2MB 与 62.8MB 的 `send_row` 同为 0.020/0.021s——字节数已退出成本结构，
剩下的是每次 handoff 的固定开销。下一个量级的改进不在带宽，在这 20ms 的构成里。
