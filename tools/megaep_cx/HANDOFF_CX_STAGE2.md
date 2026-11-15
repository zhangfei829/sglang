# Cursor 版 MegaEP stage2（GEMM2 + 回送 + 求和）交接

分支 `feat/amd-megaep-cursor`，worktree `_wt_megaep_cx`，未提交。GEMM1 见 `HANDOFF_CX_GEMM1.md`。

> **2026-11-15**：本文的数与设计是 C3-1（11-12）的旧码。之后 GEMM2 在 T ≥ 4096 改用配置 4，回送前一次发出 4 块的目的地加载，
> 见 `HANDOFF_CX_LAYER.md` 第 7 节第 1、15 条。当前 stage 2 的数见同文件第 1 节（C7，16K 950.2–955.4 µs）。

## 1. 结论（2026-11-12，C3-1）

stage2 六个尺寸都快过 AITER Mega 同日的 stage2 kernel 时间之和。

| T（每 rank） | 我的 stage2 墙钟 µs（3 轮） | 旧版：主机事件同步 µs | AITER stage2 kernel 之和 µs |
|---|---|---|---|
| 512 | 114.8–115.9 | 135.7–137.9 | 125.6 |
| 1K | 147.5–149.5 | 170.3–171.1 | 163.9 |
| 2K | 216.2–218.9 | 234.6–238.6 | 308.3 |
| 4K | 319.2–322.1 | 339.2–342.0 | 518.7 |
| 8K | 517.9–519.5 | 537.8–543.0 | 646.0 |
| 16K | 909.6–918.7 | 936.6–942.4 | 987.0 |

- 我的数：run `1112_164136`，cx_gemm2 md5 `689fec9b`、cx_stage2 md5 `4fea674d`；两臂交替 3 轮，每次都过 check 与 `CX_STRESS=3`，
  链路全程没有外来 KFD 持有者。墙钟 = 10 次背靠背 stage2 取 5 次最好，包含 kernel 之间的空隙。
- **这张表是 pol 8：`./cx_stage2 T 8`**（4 卡，常驻 GEMM2 + GPU 上同步；表里两列 = `S2POL=8:CX_DSYNC=0+8`）。
  `cx_stage2.hip` 从 `d8b67287` 起不带第二个参数也是 pol 8；之前的版本默认 pol 5（旧的主 kernel + 尾巴 kernel、主机事件同步）。
  2026-11-13 CC 在 C17 上用 `./cx_stage2 T` 测得 512 185.8–189.4 µs，用的是旧版本，测的就是 pol 5，不能和这张表或他的 stage2 对比。
- AITER：`bench_mega_moe.py`（aiter `6a80ddd`）profiling 一遍的逐 kernel 平均（4 rank 平均），stage2 = GEMM2+scatter + `ep_combine_fused_sync_0`
  + `ep_combine_fused_0`。512 / 4K / 16K 来自 run `1112_150845`，1K / 2K / 8K 来自 run `1112_164413`。
- 口径差两点，都对我不利或不确定：AITER 的数不含 kernel 间空隙；AITER 的 sync kernel 在整层里还吸收了 stage1 的跨卡快慢差，
  我的单独 stage2 循环没有这一项。最终要比整层。

AITER 同日的其余 kernel（整层目标）：

| T | GEMM1 | dispatch | compact plan | 整层 per_layer |
|---|---|---|---|---|
| 512 | 186.2 | 23.2 | 16.9 | 423.6 |
| 1K | 209.3（s1f，内含 dispatch） | — | 18.3 / 32.1（两种，9 + 3 次） | 465.0 |
| 2K | 470.3 | 49.5 | 30.2 | 942.6 |
| 4K | 788.6 | 84.0 | 54.1 | 1537.8 |
| 8K | 732.6 | 149.8 | 48.4 | 1589.0 |
| 16K | 1079.2 | 274.8 | 80.1 | 2803.4 |

## 2. 设计

```text
每个 rank（单进程驱动 4 卡，peer access）:
  g2p  持久 GEMM2: 256 WG（每 CU 一个）, 每 WG 走主机建好的 unit 表 {专家, 首行, 行数, 权重 tile}
       收尾 TDM: 整个 TRx256 tile 写进 LDS（528 B 行距）-> 每 wave 发 8 行 TDM scatter store,
                 每个目的 rank 一条; 被屏蔽的行 index = bound, 硬件丢弃 -> 直接写进源 rank 的 R[T*6][H]
  combine6s  第 0 块把 epoch 写进每个 rank 的标志槽[self] -> 每块轮询本 rank 的 4 个槽 >= epoch
             -> 一次 acquire fence -> 每 token 6 行 fp32 相加转 bf16
  epoch 奇偶交替用 R / R1 两块接收缓冲（WAR 安全的论证在 stage2 循环上方的注释里）
```

- tile 配置（`pvars_of`，下标 = 4·y + c）：c0 256x256 ns4、c1 256x64 ns6、c2 256x128 ns4、c3 256x192 ns3；y0 512 B 行、y1 y128、y2 deferred、y3 TDM。
  默认 TDM 收尾，每专家平均行数（T/16）≤ 48 用 c1，否则 c2。`CX_PCFG` / `CX_YMODE` 强制；256x256 没有 TDM 版。
- 默认 `CX_DSYNC=1`（GPU 上同步）、`CX_BAR=1`、`CX_NOEV=3`；`CX_DSYNC=0` 回到主机事件同步。

## 3. 这一轮的发现（都是 kernel trace 实测，`CX_PROF=1` + `rocprofv3 --kernel-trace`，`_cx_ktrace.py`）

1. **轮询用 acquire load 很贵。** 每个标志用 system 范围 acquire load 轮询（BAR 0）时，512 的 combine+wait 30.3–31.9 µs；
   改成 relaxed load 轮询四个槽、到齐后一次 acquire fence（BAR 1），15.9–17.1 µs；fence 用 agent 范围（BAR 2）同样 16.0–17.4。
   16K：145.8–151.6 → 128.2–134.9。run `1112_160916`，stage2 md5 `c5d707bc`，3 轮交替。
2. **同一 stream 上两个 kernel 之间插一个 event record，空隙从 0.8 µs 变成 4.2 µs。** 去掉 dsync 模式里每个 kernel 后的 event（NOEV 3）：
   gap1 4.2 → 0.8–0.9、gap2 4.3 → 0.9，512 周期 123.9–124.7 → 117.5–118.7。run `1112_163241`，stage2 md5 `f393c973`，3 轮交替。
3. **屏障还占约 6 µs。** 512 时最慢那张卡上的 combine6s 用 11.0–11.7 µs，不等待的 combine6（`CX_PROF=2`）只要 5.3–5.5 µs；
   最慢那张卡的 combine 在它 GEMM2 结束后 11.8–12.0 µs 才结束（同 run `1112_163241`）。原因未知，候选：第 0 块写标志前的 system 范围 release、
   每块对细粒度内存的轮询延迟、grid 1792 块分两批驻留各付一次轮询。需要在 combine6s 里打时间戳再定。
4. 512 的 GEMM2 本身（98.4–101.1 µs）比 AITER 的 GEMM2+scatter（104.45）快；AITER 的 combine 5.58，我的不等待 combine 5.3–5.5。

## 4. 工具

- `_cx_run.sh`（本地 `FILES=名字:git hash` 校验上传、清 CR、主机侧外来 KFD 监视）→ `_cx_chain.sh`。
  `CHAIN_ENV` 用 `,` 分条、`+` 代表空格；`S2POL=8:A=1@B=2` 给一臂设两个变量；`ROUNDS=n` 交替。
  - `SKIP_G1/SKIP_G2/SKIP_S2=1` 跳过；`PROF=1` 对每臂每尺寸跑 kernel trace；`AIT=1024+2048` 跑 AITER 自己的 bench。
  - 注意：`_cx_run.sh` 会原地清掉 `_cx_*.sh` 的 CR，之后它在节点上的 hash 会变，下次 FILES 要写清 CR 之后的值。
- `_cx_ktrace.py <dir>`：每卡 GEMM2 / gap1 / combine+wait / gap2 / 周期，跨卡 GEMM2 结束时间差，最慢那张卡的 combine 用时。
  `_cx_kt_all.sh`（容器内，`RUN=<id>`）对一个 run 的所有 trace 重跑一遍。

## 5. 下一步

1. 屏障的 6 µs：combine6s 里打 `wall_clock64` 时间戳（第 0 块写标志前后、每块轮询结束、每块结束），定位后再改。
   候选改法：标志由 g2p 的最后一个 WG 写（省掉最慢那张卡的 kernel 间空隙）；只让第 0 块轮询远端标志、其余块等本地字；combine 用常驻 grid。
2. 整层（A 版，与 AITER 同样的 stage 边界）：GPU 上的路由计划 + dispatch + GEMM1 + stage2，同口径比 AITER per_layer。
3. 整层（B 版）：一个持久 kernel。
