# 异步交接设计笔记（PD 交接 0.5-1s 停顿的根治）

## 1. 根因（已确证，非推测）

交接慢**不在传输**：
- P 侧 send 73MB 实测 **0.020s**（约 12.7GB/s，对端 install ~18ms，ctrl ~0）
- D 侧 `wire` 的定义是「D 侧 HCCL recv 阻塞时长」，**它包含"等 P 侧轮到我发"**

6 路齐发时 `wire` 升到 **0.46-1.03s**，而 install/ctrl 恒定。单流时 `wire` 仅 11-19ms，
即使 169K token 的闭包也只有 42ms。所以那 0.5-1s 全部是**等待对端主线程脱身**。

根因一句话：**P/D 两侧 driver 都是单主线程串行，HCCL 是阻塞配对，先到的一方干等。**
P 侧在跑 prefill 就不能执行 OP_SEND（集合通信必须主线程驱动），D 侧 ready 后只能空等。

### 已否决的治标修法
- `offer` 后插 `pump()`：无效，实测 rid0-4 仍 `wire` 0.5-0.64s（pump 只偷到一个瞬间，
  紧接着的下一条 prefill 又把设备占住）
- `offer` 后短等 ready（grace ≤150ms）：治标，等于用 P 侧的停顿换 D 侧的停顿
- 两者均已回滚。

## 2. 根治方向（用户定调）

> 单机版有个好性质：P 和 D 只影响对应 slot，不影响显存里其他 slot；即使对当前 slot，
> 缓存写入也是异步的。所以根本解法是**异步**，只要做好 **slot 保护**和**入场前检查**。

## 3. 两条铁律（实测得出，违反即退化）

1. **域的首传要收 0.15-0.25s 建链费** → 必须在启动期预热付掉，绝不能落在活闭包上
   （`OobFleet.warm` / `WARM_BYTES` 已实现）。
2. **driver 热路径内禁用全设备 `torch.npu.synchronize()`** —— 它会连 oob 的独立 stream
   一起同步，异步瞬间退化回同步。只许用 `current_stream().synchronize()` 或 `event.query()`。
   已核查：`decode_worker.py` 仅 4 处（1315/1327/1361/1368）且**全在启动期**，热路径干净。

## 4. 地基验证（两级，均已通过）

### 4.1 裸 verb 级 `scripts/oob_async_selfcheck.py`
对端故意霸占设备 2.3s 期间，recv 侧：`queued=0.0005s`、等待中跑完 **1032 步** matmul、
`worst=0.0002s`、三轮 `match=True`。→ **HCCL enqueue 不阻塞 host**（整条路线的前提）。

### 4.2 闭包级 `scripts/closure_async_selfcheck.py`
闭包形如真实交接：6 层 k/v + int32 页表 + int64 draft + 一个大到无法 glue 的 leaf。
发送端故意霸占设备 2s：

| 指标 | 实测 |
|---|---|
| `RECV queued` | 0.0015s（开接收几乎免费） |
| 等待期间步数 | **1126 步 matmul** |
| 三阶段推进 | frame@2.506s → leaves@2.509s（**共 3ms**） |
| `worst` 单步 | 0.0219s |
| `digest_match` | **True**（22 leaf / 17.1MB 逐字节 md5 相同） |
| `SEND held` | 3（glue buffer 正确保活） |

注：`marks` 两侧皆为空列表，`marks_match` 是空集相等的假阳性；真判据是 `digest_match`。

## 5. 已落地代码（commit 8661bd6 / daaf908）

`strategy/transfer.py`（两机 md5 `eeeecc3a`，386 行）：
- `post_closure(closure, dst, group, wire) -> (skeleton_bytes, tensor_bytes, event, keep)`
  **`keep` 必须被调用方持有**：glue 用的是临时 device memory，HCCL 还在读时被 GC
  回收 → **静默数据损坏**。
- `class ClosureReceiver(src, device, group, wire)`，`poll()` 三阶段
  `head → frame → leaves`。必须分阶段，因为每阶段的形状都藏在还没到的字节里
  （header 定 frame 大小，frame 定 leaf 布局）；但 **skeleton 一落地，所有 leaf 组
  形状全知道 → 一次性全部 post**，所以整趟只有两次等待。
- 原 `send_closure` / `recv_closure` 未动（线协议字节序列完全一致，可混用）。
- `OobPair.send/post_send` 签名天然是 `(tensor, dst, group)`，与 transfer 兼容，无需适配层。

`strategy/oob.py`：新增 `post_send` / `post_recv` / `fence` / `drain`。

### 刻意不做的事
**没有把 skeleton 挪到控制面走 TCP**。那样 D 侧确实能免掉 head/frame 两阶段，但
`handoff` 就得理解闭包结构，正好破坏「传输模块与闭包解耦」这条设计要求。

## 6. 待改 driver（方案定稿）

### D 侧：`adopt_row` 拆两阶段
现状 `adopt_row` = broadcast(vec) → broadcast(history) → `receive_row()`【阻塞点】→ 建 Row → `rows[rid]=row`
- `adopt_begin`：两次 ctrl broadcast（快，ctrl~0）+ 开 `ClosureReceiver` **post**，
  存入 `inflight[rid]`，**不发布 row**，立即返回。
- `adopt_harvest`：poll 完成者才 `alloc()` slot → `import_closure` → `ensure` →
  `import_draft` → 建 Row → `rows[rid]=row` 发布。

两个天然的安全性质：
- **在途闭包收在独立 buffer 里，slot 在落地后才 alloc** → 飞行中完全不碰 PageTable，
  自动满足「只影响对应 slot」。
- `rows[rid]=row` 是最后一步 → **未发布的 row 不会被 `step_rows` 带上车**，入场保护现成。

### 一致性陷阱（必须按此实现）
TP8 下每个 rank 各有自己的 oob pair，`event.query()` 的完成时刻**各 rank 天然不同**，
而 `step_rows` 是集合操作、`rows` 必须八卡一致。若各 rank 自行决定收割 → 批次组成分叉 → 死锁。
**正确做法**：rank0 query 决定收割 → 经 ctrl 广播告知全体 → 各 rank 再对自己的 event 做
一次 stream-local 等待（既然 rank0 已完成，其余必然将近完成，等待极短）→ 然后才 import 发布。

### P 侧：`send_row` 的 `close_row` 必须延后
`send_row` 现在 `send_closure` 后**紧跟 `close_row(row)`**，而 `close_row` 内含
`_sync_rows()`，注释自己写着 *"release zeroing must precede a different stream's reuse"* ——
这是 slot 安全的命门。异步化后必须延后到 event 完成才能 close，否则 slot 被下一条请求
复用而旧数据还在网上飞 → 恶性 bug。

### 涉及代码位置（decode_worker.py）
`step_rows` 428 / `close_row` 481 / `command` 532 / `send_row` 635 / `receive_row` 661 /
`can_adopt` 688 / `adopt_row` 704 / `admit` 743 / OP 常量 873-879
（OP_SEND=6, OP_RECV=7, OP_ADOPT=8，拟加收割 opcode）。
`command()` 结构是「一次 hdr broadcast + 按 op 分发」，加 opcode 很干净。
`handoff.py`（562 行）是 P/D 协调循环：`_decode_forever` 498，offer/ready 在主循环。

## 7. 环境与陷阱

- 两机 python 绝对路径 `/data/apps/ascend-cann9/bin/python3`
- P = A23 = 192.168.31.14 = node0；D = A22 = 192.168.31.20 = node1
- **A22 的 git 不可信**（曾出现 untracked + 旧 commit 导致两机分叉）→ 同步必须
  ssh base64 整文件推送 + md5 两机对齐；任何 py 改动都要同步两机
- ssh 起后台任务该条 ssh 必挂起但进程已起 → 不要重启，只轮询日志
- api key 是代码常量 `devkey`；压测需随机 nonce 破 prefix cache
- 日志 `/data/logs/pd_node{0,1}.log`，服务端口 8001
