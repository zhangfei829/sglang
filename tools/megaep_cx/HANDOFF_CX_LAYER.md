# 整层（cx_layer）交接 —— DeepSeek-V4-Pro MoE，EP4，a4w4，均匀路由（C3-1 → C1 → C7）

源码：`python/sglang/srt/hardware_backend/amd/moe/megaep_cx/cx_layer.hip`（dispatch、GEMM1 发射、stage 2、combine 都在这一个文件里，
GEMM1 / GEMM2 的 kernel 来自 `cx_gemm1.hip` / `cx_gemm2.hip`）。分阶段的细节见 `HANDOFF_CX_GEMM1.md`、`HANDOFF_CX_STAGE2.md`。

## 0. 接手先读（2026-11-15）

- **结果**：C7 上 6 个规模、3 轮交替都快于 AITER 同口径，16K 快 9.2%（第 1 节）。
- **代码**：分支 `feat/amd-megaep-cursor`（worktree `_wt_megaep_cx`），已推到 `origin`（`zhangfei829/sglang`）。不提 PR，所以没清理，
  探针、实验变体、节点脚本都在。真要提 PR 前：去掉 `tools/megaep_cx/_ref_tdm_hdr.h`（从容器里拷出来的 ROCm TDM 头文件），
  撤掉 qdisp3（`CX_QD3`，默认关）。AITER 的 bench 副本（节点上 `/cx/aiter_run`）不进分支。节点上另有一份在 C7、C1 的 `/data/fizhang-cx`。
- **提交里的码就是第 1 节测的那份**，提交存的是 LF：`cx_layer d66290a6`、`cx_gemm1 1ab8791d` 与第 1 节相同；
  `cx_gemm2 c13547b8`、`cx_stage2 1d7cccfe` 是第 1 节的 581e3ca9 / d2a676f9 去掉回车（C7 上那两份是 CRLF；`_cx_lfhash.sh`，2026-11-15）。
  本地签出是 CRLF，所以本地 `git hash-object --no-filters` 算出的值会不同（第 4 节第 4 条）。
- **节点**：C1、C7 在 11-14 宕机重启后 amdgpu 没加载（开机参数屏蔽它，要管理员手动加载），GPU 不可用；C2、C5、C14 有别人在用（第 8 节第 5 条）。
- **禁令**：`cx_p2p` 模式 20、21 不许再跑，`_cx_q106.sh`、`_cx_q108.sh` 不许再排（第 8 节第 3 条）。
- **访问 C7**（C1 把 IP 换成 10.210.11.19、`ConnectTimeout=40`）：

  ```powershell
  ssh -n -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=30 -o GSSAPIAuthentication=no -o LogLevel=ERROR -o "ProxyCommand=ssh -i C:/Users/fizhang/Desktop/my/id_ed25519_jh -o IdentitiesOnly=yes -o BatchMode=yes -o GSSAPIAuthentication=no -o LogLevel=ERROR -W %h:%p fizhang@10.223.239.5" -i C:/Users/fizhang/Desktop/my/id_ed25519_jh root@10.210.11.23 "..."
  ```

  `scp` 用同样的选项，一次一个文件、目标写完整路径；传完先 `sed -i 's/\x0d//'`，再 `git -C /data/fizhang-cx hash-object --no-filters <文件>` 核对。
- **恢复**（管理员加载 amdgpu 之后）：`_cx_nodechk.sh` 确认 amdgpu 已加载、UALink 4 条 active、KFD 持有者为 0 → `docker start fizhang-cx` →
  核对第 1 节那组源码哈希 → 排队列。队列照 `_cx_q107.sh` 写，用 `nohup bash /data/fizhang-cx/_cx_qN.sh > /data/fizhang-cx/qN.log 2>&1 &` 起；
  `_cx_quietrun.sh` 等 KFD 连续空 `QUIET` 秒才起跑，运行中出现外来持有者这一轮作废重跑。
- **复现第 1 节**：`_cx_q107.sh`（3 个任务 = 3 轮，每轮整层 6 个规模，再跑 AITER 的 3 个变体），C7 上 16 分钟。
  读结果用 `_cx_cmp3.sh RUN...`（我的 best / 中位数对 AITER 00）和 `_cx_lyres.sh RUN`（分阶段 + 校验）。
  AITER 是 `/app/aiter` 14b0516d2。跑的是 `_cx_ainn.py` 从它的 `bench_mega_moe.py` 改出来的副本（md5 dd01b26a，只多了关掉 RMSNorm / 残差的开关，
  AITER 库本身不动），由 `_cx_aiternn.sh` 轮流跑 11 / 01 / 00 三个变体；`_cx_ainnres.sh`、`_cx_aiktab.sh` 读它的每层时间与逐 kernel 表。
- **下一步，按收益排**（依据第 8 节第 4 条）：
  1. GEMM1 K 循环：两组寄存器轮流用 + 手写 asm 读 LDS（16K 970 µs，只有 8.9 PF，理论下界 436）。只编译、比机器码不占卡，可以先做。
  2. GEMM2 K 循环同样改（stage 2 950 µs，实测链路下界 ~750）。
  3. `CX_DPPROBE=4/5` 把 xsxg 拆开计时（第 8 节第 6 条），只用已验证的码。
- **哪些是历史**：第 6、7 节是 C1 时期的记录；`HANDOFF_CX_GEMM1.md`、`HANDOFF_CX_STAGE2.md` 里的数是 C3-1（11-11 / 11-12）的旧码。

## 1. 当前结果：C7 上 6 个规模、3 轮都快于 AITER（2026-11-14）

C7（第 8 节），q107，runs 1114_201049 / 1114_201628 / 1114_202152，`cx_layer.hip d66290a6`（机器码与 c42b5fb5 相同）
`cx_gemm1.hip 1ab8791d cx_gemm2.hip 581e3ca9 cx_stage2.hip d2a676f9`。每轮先跑我的 6 个规模、再跑 AITER 的 6 个规模，共 3 轮；
每轮都过全部校验与 `CX_STRESS=3`，起跑前与跑完都没有外来 KFD 持有者。AITER = `/app/aiter` 的 `bench_mega_moe.py` "00" 变体
（不带 RMSNorm、不带残差，与我的整层同口径），per_layer = 迭代中位数 / 4 层。

| T（每卡） | 我的整层中位数（µs） | AITER 00 per_layer | 我最慢一轮对 AITER 最快一轮 |
|---|---|---|---|
| 512 | 273.6–274.6 | 328.8–330.5 | 快 16.5% |
| 1K | 322.4–324.3 | 338.6–341.9 | 快 4.2% |
| 2K | 451.3–453.1 | 740.1–746.3 | 快 38.8% |
| 4K | 730.0–731.8 | 1248.8–1267.7 | 快 41.4% |
| 8K | 1185.1–1185.6 | 1285.0–1462.1 | 快 7.7% |
| 16K | 2038.5–2045.3 | 2253.6–2499.4 | 快 9.2% |

- AITER 的轮间波动大（8K 1285–1462，16K 2254–2499），我的在 ±0.5% 以内，所以余量按"我最慢一轮对 AITER 最快一轮"算。
- 各阶段（3 轮 best 的范围，µs）：

| T | dispatch | GEMM1 | stage 2（GEMM2 + 回送 + combine） |
|---|---|---|---|
| 512 | 23.0–23.4 | 145.6–145.7 | 101.7–102.6 |
| 1K | 28.2–28.9 | 167.0–167.5 | 124.7–126.0 |
| 2K | 39.1–39.9 | 236.7–237.6 | 181.4–182.7 |
| 4K | 55.8–56.4 | 353.9–357.8 | 317.0–317.2 |
| 8K | 91.0–92.1 | 533.6–537.1 | 561.1–563.9 |
| 16K | 169.2–170.3 | 969.6–973.8 | 950.2–955.4 |

- 同机 AITER 16K 逐 kernel（run 1114_201049，00 变体，每次调用，µs，AITER bench 自己打印的）：GEMM1 1081.7、GEMM2（收尾直接写到对端）818.6、
  dispatch 262.0、combine 同步 205.6、combine 90.4、`tdm_compact_plan` 61.6。对应到我的三段：GEMM1 973.8 对 1081.7；
  stage 2 950.2 对 1114.6（GEMM2 + 同步 + combine）；dispatch 169.7 对 323.6（dispatch + compact plan）。
- C3-1 的旧表（run 1113_142816，`cx_layer 73ebe51d`）与 C1 上的数（第 7 节）是旧码、别的节点，不再和这张表并列。

## 2. 口径

- 计时：每个 rank 的第一条流上先放一个阻塞 kernel，10 层背靠背全部入队后才放开，GPU 时间除以 10；重复 5 次报 best 与中位数。
- 每次运行都校验：GPU 算的路由计划对照主机计划、dispatch 抽样、GEMM1 抽样（scale 与 FP4 码逐位）、输出抽样（bf16 舍入以内），
  再重跑 3 次逐 16 B 比较（`CX_STRESS=3`）。run 1113_141136 / 1113_142816 全部通过。
- 交替：同一次运行里各臂按轮交替（`ROUNDS=3`），节点上有别人持有 KFD 时这一轮作废重跑（第 5 节）。

## 3. 默认值和依据（都只读运行时的环境变量，kernel 二进制不随它们变）

- **`CX_GPLAN=1`**（2026-11-13 起默认）：路由计划在 GPU 上算（qdispg、xsxp、xsxg），这是真实部署必须走的路径；主机计划只当校验参照。
  `CX_GPLAN=0` 让主机计划驱动整层，只用于诊断（`CX_G1CLK`、`CX_DPROBE` 要求它）。之前默认是 0，而所有汇报的数都是 1 —— 不带参数复现会走错路径。
- **GEMM1 的发射**：T < 2048 时 4 个 kernel（主 tile + 3 种尾巴）分在 4 条流上、用 GPU 上的标志同步；T ≥ 2048 合成一个 kernel。
  2K 按标志的路径不稳：run 1113_134811 里 4 轮中 2 轮 513.7 / 515.3，另 2 轮 1008.8 / 1013.0（GEMM1 921–945 µs，像 4 个 kernel 串行了）；
  合并的路径 4 轮 534.4–538.1。所以 2K 改走合并（`g1cut = 2048`）。
- **`CX_G2IW=1`**（默认）：GEMM2 里 token 行全部落在本单元行数之外的 wave 跳过 LDS 读、WMMA 和 y 暂存。
  run 1113_142816（同一份码，开 / 关交替 3 轮，best）：512 305.1–308.1 / 310.5–312.9，1K 365.4–369.4 / 373.3–376.0，2K 513.3–516.5 / 527.7–531.5；
  4K、8K、16K 两臂区间重叠。
- `cx_stage2` 的默认 pol 改成 8（`HANDOFF_CX_STAGE2.md` 那张表的路径）。

## 4. 已知异常（未解决，别把它们当结论引用）

1. **2K 按标志的串行化，根因未查。** 4 个 GEMM1 kernel 都有真实 tile，每个在 trace 里各跑 225–272 µs；推断：按上界开的网格里多余的 WG
   直接返回 + 每 CU 只容得下一个 WG（~300 KB LDS）+ 派发顺序，使 4 个 kernel 排成串行。验证需要 GPLAN 下的每 WG 时钟（`CX_G1CLK` 目前与 GPLAN 不兼容）。
2. **这个模式下 rocprofv3 的时间戳不可信**（run 1113_135239）：每 5 次左右派发就有一次偏移 ~9 ms，同一队列上后一个 kernel 先于前一个开始。只用 duration。
3. **`CX_CTS`（combine 时钟探针）**：rank 0、1 的读数混进了上一次调用留下的旧值（块起点相差 ~8 ms），只有 rank 2、3 可信。
   rank 2 在 16K 上第一块等其他 rank 的标志等了 198 µs，每块求和的中位数 97–102 µs（8K 49–51，512 约 4）。
4. **`git hash-object --no-filters` 对 CRLF 文件在 Windows 与节点上给出不同的哈希**（字节相同：拉回本地重算一致）。
   FILES 校验只对 LF 文件可靠；CRLF 文件要拉回本地算，或者在节点上去掉 CR 后用 md5。

## 5. 工具（`tools/megaep_cx/`，节点上在 `/data/fizhang-cx/`）

- `_cx_qN.sh` → `_cx_quietrun.sh`：一个队列一个 launcher（FILES + 每个任务的 CHAIN_ENV）。等 KFD 连续空 90 s 才开始；
  运行中出现别的持有者这一轮作废（`run void`），下一个空窗重试；其他失败停队列。每个尝试的日志 `quietrun_<任务>_<尝试>.log`，
  新队列会覆盖同名日志，先挪走（`q6logs/`、`q7logs/`）。
- `_cx_follow.sh LOG`（`FROM=行号`）：等到下一个里程碑行再返回。
- `_cx_lyrun.sh [RUN] ["sizes"]`：一次运行里每个臂的整层结果行（缺省最新的运行目录）；`_cx_lygrep.sh`：所有运行。
- `_cx_ktnames.py`、`_cx_lytrace.py`：kernel trace 的名字 / 队列 / duration 与逐层的 GEMM1 阶段。
- `_cx_g1next.sh`（`KD=`）：把 `/cx/next/cx_gemm1.hip` 编成探针二进制，列 scratch 溢出，逐 kernel 和交付版本比 ISA。
- `_cx_cmp3.sh RUN...`：每个 T、每个 run 一行，我的 best / 中位数对 AITER 00 的 per_layer 与 min / 4。
  `_cx_lyres.sh RUN`：一个 run 的整层分阶段时间，以及校验、压力比较的结论计数。
- AITER：`_cx_aiternn.sh T`（链里写 `AISH=/cx/_cx_aiternn.sh`）跑三个变体；`_cx_ainnres.sh RUN...` 读每层时间；
  `_cx_aiktab.sh RUN [T...]` 读它 bench 自己打印的逐 kernel 表。
- `_cx_g1loop.sh [ISA]`（`WANT=`、`BLK=`）：从整层 ISA 切出 `g1fourp`，按基本块数 WMMA、`ds_load`、`s_wait_dscnt`；`BLK=` 打出一个块的指令序列。
- 节点：`_cx_nodechk.sh`（只读体检）、`_cx_c7_setup.sh`（在 C7 解包工作目录、建容器）、`_cx_bootchk7.sh` 与 `_cx_kfdmsg.sh`（宕机后只读取证）；
  跳板机上 `_fz_banners.sh`（各节点 sshd 是否应答）、`_fz_waitbanner.sh IP`（等一个节点的 sshd 回来）。

## 6. 下一步

- **16K：`CX_XTM=1`（XT 按 token 连续存放）在 C1 上实测 6 档都不慢、16K 中位数快 40–50 µs，已改成默认（`cx_layer.hip 250eb7b3`）。**
  设计：XT 从 28 个 K 平面改成按 token 连续 `[4T][3840]`（码在前，第 g 组在字节 16g；尺度记录在 3584 处）；`qdispg<true>` 每条 store
  指令写连续 512 B（原来一个 (token, rank) 写成 28 段 128 B、分在相隔 4T×128 B 的 28 个平面里，外加 XTS 里一条 256 B 记录）；
  `xsxg<true>` 从行尾读尺度；GEMM1 用 `G1Args::xp` 换 gather 地址。`CX_XTM=0` 回到 K 平面；计时行里 `XT rows / planes` 标出走的是哪种。
  实测：C1，runs `1113_163937`（16K/8K/4K）、`1113_164225`（512/1K/2K），两臂交替 3 轮，`cx_layer.hip 1115244e`（默认关、`CX_XTM=1` 开）
  `cx_gemm1.hip 99561f96 cx_gemm2.hip 640cb870 cx_stage2.hip 2895c8c8`（LF；后两个就是交付的 f454b083 / d8b67287 去掉 CR），
  每次都过全部校验与 `CX_STRESS=3`，没有外来 KFD 持有者。中位数，µs：

  | T | 整层 默认 | 整层 CX_XTM=1 | dispatch 默认 | dispatch CX_XTM=1 |
  |---|---|---|---|---|
  | 512 | 329.6–332.0 | 327.5–328.8 | 25.4–26.3 | 23.3–23.8 |
  | 1K | 423.7–433.0 | 420.8–426.5 | 30.3–31.1 | 28.9–29.5 |
  | 2K | 599.9–610.4 | 595.0–602.3 | 43.7–43.9 | 40.9–41.2 |
  | 4K | 941.4–947.9 | 934.9–938.9 | 66.2–68.3 | 57.4–57.6 |
  | 8K | 1545.5–1556.6 | 1527.2–1530.4 | 111.5–112.2 | 94.6–95.9 |
  | 16K | 2791.3–2793.8 | 2741.4–2750.7 | 206.0–206.8 | 173.9–174.5 |

  16K 的 GEMM1 best 也从 1219.0–1228.2 降到 1207.2–1209.2；stage 2 不变（1395–1402）。16K dispatch 现在 ~154 MB / 174 µs = 0.89 TB/s，
  离单卡出口上限（1.31–1.34，CC `DESIGN_PREFILL.md` §2b）还差约 55 µs。
  **C1 的绝对数不能和第 1 节（C3-1）比**：同一份码、同一个编译器（两边都是 HIP 7.16.26315），C1 上 stage 2 慢 25–50%
  （16K 1395–1402 对 907–995，512 133.5–134.9 对 107.5–108.4），dispatch 相同，GEMM1 −13%～+8%。与 AITER 比要在 C1 上重测 AITER。
- **C1 环境（2026-11-13）**：10.210.11.19（`heliosm-dvt-ct1`），root，经跳板机 10.223.239.5，密钥 `Desktop\my\id_ed25519_jh`，两跳都要
  `-i`，所以用 `ProxyCommand` 而不是 `-J`。容器 `fizhang-cx`（镜像 `rocm/fw-bringup:gfx1250-atom-k3-20261113`，`/data/fizhang-cx` 绑定到 `/cx`），
  `_cx_c1_setup.sh` 把 `/tmp/cx` 里上传的文件去 CR 后装进去并打印哈希；队列 `_cx_q11.sh`（XTM A/B）、`_cx_q12.sh`；
  `_cx_wait.sh LOG N` 等到队列日志里第 N+1 个"尝试结束"标记再返回。驱动参数 `noretry=-1 halt_if_hws_hang=1`（C3-1 是 `1 / 0`），
  内核 7.0（C3-1 6.14）。同机有 K3 组的空闲容器 `k3arab_1113`（只有 `sleep infinity`）。
- **C3-1 在 2026-11-13 被清场，`fizhang-cx` 没有重启。** 14:35:25 与 15:07:09 两次，所有在跑的容器 SIGTERM、30 s 后 SIGKILL；
  15:06:52 `vigokhal` 执行 `sudo bash kick_script.sh`，同一秒所有其他用户的会话被杀。第一次的执行者在 sudo 日志里查不到。
- **1K 的 GEMM1 尾巴，完整 196–198 µs 比只做加载多的 ~30 µs 几乎全在主循环里，收尾只占 ~7 µs**
  （run 1113_143304，`/cx/kg1p`，源码 md5 `17e21b4d`，其余 115 个 kernel 的 ISA 与交付版本逐条相同；3 轮，单卡）：

  | 1K（µs） | 带收尾 | 不带收尾 |
  |---|---|---|
  | 只做加载 | 166.7–167.6（tsel 24） | 159.0–160.6（tsel 23） |
  | 加载 + 计算 | 196.0–198.8（tsel 18，交付） | 190.0–190.2，另一轮 201.6（tsel 22） |

  512 与 2K 同向：加计算多 15–25 µs，加收尾多 5–8 µs。→ 常驻 kernel 在收尾时预取下一个 tile 最多省 ~7 µs；
  要省的是主循环里加载流被计算打断的那部分（其中权重片段的 LDS 读占 ~10 µs，见 `HANDOFF_CX_GEMM1.md` 的探针 20）。
  注意：`HANDOFF_CX_GEMM1.md` 第 5 节的"只加载"（tsel 13）也带着收尾。
- 权重流：GEMM1 尾巴只做加载约 14 TB/s；微基准里同样形状的加载 144–154 µs，单纯的流每 CU 一个 WG 能到 17.3 TB/s，
  在途从 1 段加到 2 段速度不变 —— "加在途字节"这条路之前已经排除。
- 8K / 16K：combine 里等其他 rank 的时间（rank 间不齐）和求和本身（16K 每块 ~100 µs）。
  更正：发送端先求和不可行 —— GEMM2 按专家排行，一个 token 的 6 行在不同 WG 上算出，发送端拿不到一个 token 的全部行。

## 7. 2026-11-14，C1：GEMM2 配置 4 进整层默认；与 AITER 同机交替

**结论：C1 上 4K 远快于 AITER；16K 六轮全输（我 2666，AITER 扣 RMSNorm + 残差后 2366–2610）。差距全在 stage 2。**

1. **改动**（`cx_layer.hip d9204da7`）：GPU 路由计划 `xsxu_wg` 从固定 256 个 GEMM2 WG 推广到 256 或 512 个（每 XCD `per = nwg / 8` 个 WG，
   每个 lane 排 `per / 32` 组）；于是整层可以用 GEMM2 配置 4（4 wave、256×128、两 WG / CU、y tile 放在环里）。
   T ≥ 4096 且没设 `CX_PCFG` / `CX_YMODE`、用普通推送变体时默认走配置 4。第一格（T=512，两种配置）GPU 计划 0 处不一致、输出校验与
   `CX_STRESS=3` 全过（run 1114_135324，`efbc9902`）。
2. **配置 4 对配置 2，整层 best（µs），3 轮交替**（runs 1114_135402 / 135527 / 135651，`cx_layer efbc9902 cx_gemm1 99561f96
   cx_gemm2 994f912b cx_stage2 ee350ce9`，`CX_PCFG=4` 显式指定）：16K 2663.9 / 2666.1 / 2666.1 对 2746.0 / 2738.8 / 2746.4
   （stage 2 1314.8–1323.1 对 1398.2–1399.4）；4K 918.4–926.8 对 923.4–931.6。
3. **同一次运行里的 AITER**（`bench_mega_moe.py`，`/app/aiter`，per_layer = 4 层中位数 / 4，含 RMSNorm + 残差）：
   16K 2779.5 / 3007.8 / 2988.2，减 398.2（`_cx_rmsres.py`）后 2381 / 2610 / 2590；4K 1653.8 / 1657.2 / 1661.0。
   AITER 的轮内很稳（min 与中位数差 < 1%），轮间差 8%，原因未知。→ 16K 三轮都输（2666 对 2381 / 2610 / 2590，慢 2–12%；
   此处原写"我赢后两轮约 3%"是错的，2666 大于 2610）；4K 未扣 RMSNorm 也快 ~44%。
   默认改成配置 4 后再交替 3 轮（q71，runs 1114_140808 / 140912 / 141016，`cx_layer d9204da7`，不设 `CX_PCFG`）：我 16K 2666.0–2666.5，
   AITER 扣除后 2607.5 / 2365.5 / 2386.5，仍然全输。AITER 两档（~2370 与 ~2600），我要稳赢得到 ~2350 以下，即再省 ~316 µs。
4. **差距在 stage 2**：CC 在 C1 上测的 AITER stage 2 是 ~1039–1056（`HANDOFF_MEGAEP_455.md` 1443–1458），我的 1315–1323。
   stage 1（dispatch 174 + GEMM1 1207–1212）与 AITER 的 E0→E1（~1030–1270，不含 dispatch）同量级。
5. **C1 上 GEMM2 + 发送的耗时按"本卡 GEMM2 的 CU 时间 + 每个远端字节一份固定的 CU 时间"累加**，换配置、换发送方式都在 ~1190–1300：
   配置 2 推送 1294–1300，配置 4 推送 1227–1234，转发 64 CU 1190–1203（GEMM2 在 192 CU 上本地就要 1049–1057），转发 48 CU 1289–1313，
   转发 32 CU 1896–2740（stage-2 测试台，runs 1114_095858、1114_113721、1114_122658）。
6. **在 C1 上已排除的 stage-2 原因**（stage-2 测试台，16K，3 轮）：发完立刻等（`CX_WST`，1114_133058）、VMM 接收缓冲（`CX_VMM`，同上）、
   单视图散写（`CX_RFLAT=1`，1114_060802）、目的行连续（`CX_S2SEQ`，1114_083536）、读写分 wave（`CX_XS`，1114_075352，更差 1739）、
   不缓存（`CX_RUC`，更差 1506–1510）、寄存器远端写（1114_063651，4× 更差）、tile 高度 / 加载量（1114_133810：惩罚随 tile 高度变大，
   64 行 ~350、128 行 ~450、192 行 ~522）、AITER 的 gather-store 缓存策略（它用默认值 0，与我相同，`mxfp4_preshuffle_gfx1250_tdm.py:2511`）、
   XNACK（容器里 `HSA_XNACK=1`，但 `rocminfo` 报 `XNACK enabled: NO`）。唯一有效的是错开发送（`CX_KST=1`，配置 2：1368–1375 对 1413，1114_071303）。
7. **更正**：之前估计"GEMM1 与 GEMM2 分 CU 并行能把 16K 从 2400 降到 ~2020"是错的。run 1114_130934（`cx_layer 0ca3f308`）：
   顺序执行 2732.0–2740.7，GEMM2 放在 128 个 CU 上与 GEMM1 并行 3008.9–3017.6；GEMM2 + 推送的 CU 时间 ~315 ms·CU，与 CU 数无关。
8. **CU 掩码规则**（cx_cumap，runs 1114_125951 / 130212 / 130726）：掩码位 `32w + b` → XCD `b % 8`、SE `(b/8) % 2`、SA `b/16`；
   每 XCD 32 CU = 2 SE ×（SA0 9 个 + SA1 7 个）。每 CU 一个 WG 的常驻 kernel 只有在每个 XCD 的掩码 CU 在两个 SE 上一样多时才放得下，
   这解释了 `CX_FWD=40/56` 坏掉。好的掩码：前 m/4 个字全满，m % 4 == 2 时再加一个 `0x0000ffff`。
9. **C1 驱动**：DKMS amdgpu 7.1.0.31300009，内核 7.0.0-28，`mtype_local=-1 mtype_remote=-1 noretry=-1`（全是默认），改它们要重载驱动（红线）。
10. **C3-1（2026-11-14 14:02）**：`/sys/class/kfd/kfd/proc` 不存在 = amdgpu 没加载，不可用。a08-1：32 个 render 节点（分区模式），不适合 EP4 对比。
11. **配置 4 推送时一个 WG 的时间去了哪**（计时探针 `CX_G2TS=1`：`cx_gemm2.hip` P & 4294967296，wave 0 用 100 MHz 墙钟分段累加；
   `cx_gemm2 54a053dd cx_stage2 57731e9b`，所有交付 kernel 的 ISA 不变：整层 96/96、测试台 86/86；run 1114_142819，16K，每 WG 44.5 个单元，µs）：

   | 段 | 推送 | 本地 |
   |---|---|---|
   | K 循环 | 423–439 | 584–611 |
   | K 循环结束到回送发出（写 y 进 LDS、取目的地、发 TDM 写） | 450–489 | 63–67 |
   | 等回送完成 | 149–202 | 38–39 |
   | 到下一个单元的 K 循环 | 28 | 40–42 |

   推送的 K 循环更短，是因为同 CU 的另一个 WG 卡在收尾时，这个 WG 独占计算单元。4K、2K 同向（1114_142819、1114_142745）。
12. **每个 wave 最多 10 个 TDM 写在途不是原因**（q73，runs 1114_143117 / 143150，同一份码）：配置 4 换单视图（每 8 行 1 个 TDM 写）
   16K GEMM2+发送 1230.7 / 1231.2 / 1234.8，对配置 4 的 1227.4 / 1216.7 / 1214.9；4K、2K 也持平。
13. **本地读不挤远端写**（`cx_p2p` run 1114_121256，全部 CU）：只写 1411.2 GB/s；wave 0–3 远端写、wave 4–7 本地读时写 1397.8；
   同一个 wave 先写再读 1169.8。
14. **C1 是偏慢的节点**（CC：单卡 GEMM1 16K ~1100 对 C17 928，GPU3 时钟偏低，`HANDOFF_MEGAEP_455.md` 1476–1477）。
   CC 在 ct11 上的同口径表（同文件 1443–1458）：AITER stage 2 16K 991.4、CC 927.9；CC 用我的旧快照测得我的 stage 2 16K 1033。
15. **推送惩罚的根因：每块的目的地加载排在前几块的远端写后面。** 收尾原来每 8 行一块：先 `global_load` 这块的 `dst`、
   `s_wait_loadcnt 0`、再发这块的 TDM 写；下一块的 `dst` 加载于是排在上一块的远端写后面，每次约 2 µs，4 块串行。
   本地写不加载 `dst`，所以没有这段。改成收尾开头（写 y 进 LDS 之前）一次发出 4 块的 `dst` 加载（`cx_gemm2.hip`，现在是所有 TDM 推送 kernel 的默认；
   P & 8589934592 = 旧方式，测试台 `CX_DSER=1`、整层 `CX_DSER=1`）。q74（run 1114_145011，`cx_gemm2 11ad23d4 cx_stage2 e89c0ad3`，
   配置 4，同一份码用环境变量切换，3 轮交替；校验与压力全过）GEMM2+发送（µs）：

   | T | 旧方式 | 提前加载 |
   |---|---|---|
   | 16K | 1228.9–1232.9 | 895.8–900.8 |
   | 4K | 436.6–443.8 | 307.4–310.9 |
   | 2K | 297.6–298.3 | 200.3–202.8 |

   stage 2 整段 16K 1332.7–1335.7 → 1009.8–1016.0。单视图再叠加无收益（891.6–899.2）。
   探针（run 1114_145219）：16K 每 WG "K 循环结束到回送发出" 450–489 → 78–84，等回送 192–217，K 循环 511–541，WG 总计 826–853（本地 780–789）。
   默认化之后（`cx_gemm2 581e3ca9 cx_stage2 d2a676f9 cx_layer d38abf83`）的机器码：新默认配置 4 推送与 q74 的提前加载变体逐条相同，
   `CX_DSER` 变体与旧默认逐条相同，整层只有 13 个 TDM 推送 kernel 变化，其余 83 个不变（`/cx/kd`，`_cx_dpreisa.sh`）。

## 8. 2026-11-14 晚，C7：3 轮全胜；两次宕机与 `cx_p2p` 模式 20/21

1. **C7 环境**：10.210.11.23（`heliosm-dvt-ct7`），root，访问方式同 C1（两跳都 `-i Desktop\my\id_ed25519_jh`，用 `ProxyCommand`）。
   amdgpu 7.1.0.31300009（`noretry=1 halt_if_hws_hang=1 mtype_local=0 gpu_recovery=0`），UALink 4 条 active，HIP 7.16.26315，
   镜像 `rocm/fw-bringup:gfx1250-atom-k3-20261113`，容器 `fizhang-cx`（`/data/fizhang-cx` = `/cx`），AITER 在 `/app/aiter`。
   开机参数带 `modprobe.blacklist=amdgpu`（C1 也是）：重启之后驱动不会自己加载，要管理员手动加载（加载驱动是红线，不自己做）。
2. **结果**见第 1 节（q107）。
3. **两次宕机，最可能是 `cx_p2p` 的新模式 20/21 造成的。两个模式已在源码里禁用**（`cx_p2p.hip 9f9ae381`，参数里有 20 或 21 就 ABORT；
   C1、C7 节点上的副本已换成这一版）。
   - C1：q106 的第一个任务 `_cx_p2pg.sh 64 16 21 20` 起跑后，19:43 节点挂死，看门狗硬复位，19:45:38 开机，amdgpu 没加载。
   - C7：q108 的第一个任务是同一条命令（64 MB，模式 16、21、20）。20:27:25 起跑，20:27:36 起 ssh 连不上；上一次开机的日志停在 20:27:01；
     BMC SEL 20:41:38 记了 `Processor #0xa8 Uncorrectable machine check exception`；20:42:26 重新开机，amdgpu 没加载，`fizhang-cx` 退出（255）。
     run 目录 1114_202723、q108 与 quietrun 的日志都没落盘。
   - 宕机前几分钟两台都在跑 AITER，日志里成串出现 `amdgpu_amdkfd_restore_userptr_worker: Failed to resume KFD`。C1 当天 06:12–18:55
     共 718 行、节点一直没事，C7 20:11–20:26 共 418 行，都只出现在 AITER 运行的时段，所以这条报错不是宕机的直接原因（`_cx_kfdmsg.sh`）。
   - 模式 16（只写）与 17/19（只读远端，异步与向量）以前在 C1 上跑过多次（q59 / q63 / q64，runs 1114_124050 / 124124 / 124158）。
     新的只有：模式 20 = wave 0–3 用 TDM 往对端写、wave 4–7 用 `global_load_async_to_lds_b128` 读同一块对端区域，4 张卡两个方向同时；
     模式 21 = 只读，每个 wave 每单元 32 个异步读、`s_wait_asynccnt(31)`，在途最多 63 个。地址不越界、LDS 够用，机制未知。
   - **更正**：之前写的"C1 宕机与 q106 无关"是错的。q106.log 是 0 字节可以只是硬复位丢了页缓存；hipcc 3.8 s 之后 GPU 部分正好落在宕机时刻。
   - `_cx_q106.sh`、`_cx_q108.sh` 的任务 1、2 永远不再排队（它们 FILES 里的 `cx_p2p.hip` 是旧哈希，quietrun 也会拒绝）。
4. **16K 离理论下界还有多远**（峰值按 FP4 19850 TFLOPS、HBM 21 TB/s、每个对端单向 1600 GB/s × 3 个对端）：

   | 段 | 工作量 | 理论下界（µs） | 按实测出口 ~1.4 TB/s | 实测（µs） |
   |---|---|---|---|---|
   | GEMM1 | 8.66e12 FLOP | 436 | — | 969.6–973.8 |
   | GEMM2 + 回送 | 4.33e12 FLOP；1.05 GB 远端行 | 218；220 | ~750 | 950.2–955.4 |
   | dispatch | ~154 MB 远端 | 32 | ~110 | 169.2–170.3 |

   - 软件上最大的空间是两个 GEMM 的 K 循环：GEMM1 ≈ 8.9 PF（峰值的 45%）。CC 的微基准里每步从 LDS 重读 W 与 h 时只有 8.8 PF，
     双寄存器组 + asm 读能到 17–24 PF（`HANDOFF_MEGAEP_455.md` ~893–965）。我的 GEMM1 主循环每 128 K 是 16 个 WMMA、27 个 `ds_load`、
     再 16 个 WMMA，`s_wait_dscnt` 只等上一半的读（`_cx_g1loop.sh`，`kh/a/cx_layer.s`）—— 等待的位置是对的，慢在读本身。
   - stage 2 离实测链路上限 ~750 只差 ~200；再往下要么链路本身变快，要么回送的字节变少（发送端先求和不可行，见第 6 节末条）。
5. **其他节点（20:50 查）**：C14 有 13 个 KFD 持有者、每卡 419–460 GB 显存在用；C2 有 10 个持有者、SDMA ring 持续超时；
   C5 有 12 个持有者。都不能用。C1、C7 等管理员加载 amdgpu。
6. **dispatch 的两个改法无收益、已撤回**（C1）：qdispg 改用 TDM 写（q104，run 1114_191219，`cx_layer ffabdb11`）；
   xsxp 多个 tile 并行（q105，run 1114_193317，`cx_layer cd9decf8`）。`cx_layer d66290a6` 只保留了 `CX_DPPROBE=4/5` 两个计时探针，
   用来把 xsxg 拆开计时：4 = qdispg + xsxp + xsxg 的 units WG（不含 scale 拷贝），5 = qdispg + xsxp + xsxg 的 scale 拷贝（不含 units）；
   两者都不等标志，不会挂住，只影响"dispatch 单独计时"那一项，测完把 `scnt` 清零。这组 A/B 还没跑。
