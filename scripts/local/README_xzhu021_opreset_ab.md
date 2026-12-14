# 以 `xzhu021` 账号提交 910-920 的 opacity-reset A/B

这份文档给 `xzhu021`（或任何第二个账号）使用，命令可以逐条复制粘贴。

## 最终配方（2026-12-12 定版）

**`--enable_opacity_reset` + `--init_color_gray`，DC floor 保持 0.01，点数走自动档。**

| | 全图 PSNR | 前景 PSNR | 品红像素 |
|---|---|---|---|
| off 基线（无 opacity reset） | 26.88 | 22.18 | 15,123 |
| **定版配方** | **28.67** | **23.99** | **12,761** |
| 差 | **+1.79 dB** | **+1.81 dB** | **−15.6%** |

三项同时更好，这就是这轮要找的东西。测它的作业是 `14443357`（commit `1e699a2`），
产物在 `output/lilang_910_920_grayseed/`。

配方等于这些开关，其余全部保持缺省：

```
--enable_opacity_reset          # PSNR 的主要来源：+1.50 dB
--init_color_gray               # 种子从中性灰起步，不再取源像素颜色
--first_frame_color_margin 0.01 # 灰种子下是空转（抬起 0/38569），留着无害
--dc_floor_projection 0.01      # 保持 0.01，不要抬，见下面三条
（不传 --densify_child_color_parent）
（不传 --densify_target_points / --edgs_fps_target_points → 自动档 38569）
```

对应的流水线环境变量：

```bash
WORK_NAME=<新的目录>  FRAME_ST=910  FRAME_ED=920
DC_FIX=all  DC_MARGIN=0.01  DC_FLOOR=0.01
OPACITY_RESET=1  CHILD_COLOR_FROM_PARENT=0  INIT_COLOR_GRAY=1
# POINTS 不设 → 自动档
RENDER_CAMERAS 默认就是 "2 3"
```

整条命令（`TAOGS_PYTHON` 和 `TORCH_HOME` 必须在**当前 shell** 里 export 过，
`--export=ALL` 才会带上它们）：

```bash
cd ~/ZXL/TaoGS
export PATH=/opt/slurm/bin:$PATH
export TAOGS_PYTHON=/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python
export TORCH_HOME=/hpc2hdd/home/ntang745/.cache/torch
WORK=lilang_910_920_grayseed
mkdir -p "$PWD/output/$WORK/logs"
sbatch --parsable --job-name=op910_grey --partition=emergency_gpu \
  --gres=gpu:a800:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 \
  --output="$PWD/output/$WORK/logs/pipeline_%j.log" \
  --export=ALL,WORK_NAME=$WORK,FRAME_ST=910,FRAME_ED=920,DC_FIX=all,DC_MARGIN=0.01,DC_FLOOR=0.01,OPACITY_RESET=1,CHILD_COLOR_FROM_PARENT=0,INIT_COLOR_GRAY=1,PREPARED_INPLACE=1,REUSE_PREPARED=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048/prepared,SOURCE=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  scripts/local/pipeline_opacity_reset_ab.sh
```

评测：

```bash
PY=/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python
$PY scripts/local/dcfix_eval_fast.py --frames 10 --camera-ids 2 3 --workers 32 --per-frame --per-camera \
  --run "off=$PWD/output/lilang_910_920_opreset_off/render" \
  --run "grey=$PWD/output/lilang_910_920_grayseed/render"
```

**三条已经试过、都被否掉的路，别再走：**

| 别做 | 实测 | 作业号 |
|---|---|---|
| 抬 DC floor | 灰臂上 0.30 → 品红 **+43.3%**、PSNR −0.52 dB（被高阶 SH 绕过） | `14455180` |
| 砍点数 | 20,000 点 → PSNR −0.52 dB、品红 **+25.7%** | `14450758` |
| 继承母点颜色 | 品红 **+37.2%**（拆掉了混合规则附带的抬绿副作用） | `14430849` |

剩下的品红要靠"总绿下限"（限制绿通道高阶 SH 系数）才能治 —— frame 1 的确认品红点
100% 是 SH 把总绿拉到 0。这条**没有实现**，是有意停在这里。

## 100 帧尺度上的三个作业（2026-12-13/14）

定版配方在 100 帧的整段上再跑一遍，点数固定 20,000，相机 2、3，帧 0..99：

| 作业 | 内容 | 用时 | 全图 PSNR | 前景 PSNR | 品红像素 | 占全图 |
|---|---|---|---|---|---|---|
| `14504489` | 910-1010，灰种子 + opacity reset | 12:42:52 | **28.94** | **23.49** | 91,804 | 0.0149% |
| `14509409` | 910-1010，灰种子，**关掉** opacity reset | 13:27:13 | 26.96 | 21.46 | **84,606** | 0.0138% |
| `14508896` | 110-210，灰种子 + opacity reset（自己预处理） | 06:41:05 | **29.71** | **23.58** | **69,282** | **0.0113%** |

### opacity reset 在 100 帧尺度上依然划算

同一段、同一份 prepared、只差这个开关：**PSNR +1.98 dB、前景 PSNR +2.03 dB、品红 +8.5%**。
比 10 帧尺度上（+1.50 dB、品红 +10%）更划算。

最显眼的是 **frame 0**：没有 reset 时它的 PSNR 只有 22.87、前景 16.76；
有 reset 是 35.04 / 29.21 —— **差 12.2 dB**。首帧是 EDGS 种子刚落地、谁都没挣到
不透明度的时刻，reset 让所有点从零重新挣，反而把首帧救回来了。无 reset 那臂最差的一帧
（相机 3）前景 PSNR 只有 13.76。

品红代价集中在难帧上：32 帧变多（+27,414 px）、68 帧变少（−20,216 px），净 +7,198。
差最多的几帧是 f80（+9,317）、f52（−4,323）、f79（+3,616）。

### 品红是尖峰分布，不是均匀铺开

第一段：11 帧（≥2000 px）占 49.6%，最集中的 5 帧占 34.8%，另外 51 帧只占 14.2%。
第二段：6 帧（92~97，连续一段）占 41.6%，55 帧只占 19.5%。
而且品红多的帧正是 PSNR 低的帧（f11: 25.3 dB / 2,804 px；f80: 27.4 dB / 13,578 px；
干净的 f0: 35.0 dB / 171 px）—— 品红是"难帧"的伴随现象。

### 第二段是自己预处理的

`14508896` 没有复用 ntang745 的 prepared（那份是 `drwx------`，组里读不到），
是流水线自己跑的 CoTracker3：32 个相机、约 35 分钟、可见性在原始 4096x3000 像素上跟踪
（`--visibility-resolution native`，和参考 prepared 一样）。产出的画布几何与第一段
**逐字段一致**（content 2048x1500 / offset 0,0 / reference content 1475x1080）。

两段**不是**受控对比（内容不同：910-1009 对 110-209），只能横向参考。
迭代数和点数是两段一样的（运动 6,000 步/帧、外观 10,000 步/帧；运动 20,000 点、
外观 180,000 点）；第二段快 3 倍是因为 gpu1-36 比 gpu1-29 快 2.2 倍。

为了自己预处理能跑通，流水线修了三处（`ffd12ad` / `48a878d` / `1baa93b`）：
透传 `--visibility-resolution`（默认 native，否则和参考 prepared 不是同一份数据）、
预处理完成判据改成 `visibility.npz`（否则中断后会被跳过）、视图目录带上相机标定
（`transforms.json`，否则报 "No COLMAP calibration under ..."）。

## 工作约定（2026-12-09 起）

分工变了：**代码、提交、训练产物全部在 `xzhu021` 自己这边**，原来的账号
（`ntang745`）只负责提供数据。

| | 在哪 | 说明 |
|---|---|---|
| 代码 / 提交 | `/hpc2hdd/home/xzhu021/ZXL/TaoGS` | 本账号的 clone，改动直接 commit 并 push 到 fork |
| 训练产物 | `~/ZXL/TaoGS/output/<WORK_NAME>/` | `run/`、`render/`、`logs/` 都在这里 |
| 渲染口径 | 只渲染相机 **2 和 3** | `RENDER_CAMERAS` 默认值，评测也只看这两个 |
| 数据（只读） | `ntang745` 的 prepared、HiFiHuman、conda env、torch.hub 缓存 | 组权限只读共享，那边不再被写 |

所以下面**方案 A 是标准做法**；方案 B（产物写进 `ntang745` 的仓库）不再使用。
账号提交配额也只影响各自：`ntang745` 的 `GrpSubmitJobs = 0` 提交不了作业，
`xzhu021` 的为空（不限），作业照常提交。

### 环境也由数据侧提供

conda 环境 `taogs` 是**共享的那一份**，在 `ntang745` 那边：

```
/hpc2hdd/home/ntang745/.conda/envs/taogs        drwxr-s---   组只能读 + 执行
```

所以本账号**装不了东西进那个环境**（`site-packages` 同样是 `drwxr-s---`），
环境、依赖、CUDA 扩展的变更都得由数据侧做。三条具体后果：

- **解释器只有这一个**。`conda activate taogs` 在本账号不成立（`~/.conda/envs` 是空的，
  共享 base 里也没有 `taogs`），所以只能用 `TAOGS_PYTHON=/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python`。
  要用自己的环境，得另建并**重新验证**，不能当成同一个环境用。
- **光栅器是编译好的 `.so`**（`site-packages/diff_gaussian_rasterization/_C.cpython-310-x86_64-linux-gnu.so`，
  普通安装，不是 editable）。改了 `third_party/diff-gaussian-rasterization-taming` 的 CUDA 代码之后，
  `scripts/local/build_rasterizer.sh` 要由数据侧重建并装回那个环境——它会 `conda activate taogs`
  并覆盖 `site-packages` 里的二进制，本账号跑不了。
- **重建时不能有作业在跑**：appearance 阶段是**另一个** python 进程，它会在中途换掉新的二进制。
  脚本开头也写了这条警告。

## 为什么要换账号

`ntang745` 的 Slurm 账号关联被管理员限制了：

```
sacctmgr -n show assoc where user=ntang745 format=Account,User,QOS,GrpSubmitJobs
      root   ntang745 a128m512u,a128m512u+         0     <- GrpSubmitJobs = 0
sacctmgr -n show assoc where user=xzhu021 format=Account,User,QOS,GrpSubmitJobs
      root    xzhu021 a128m512u,a128m512u+                <- 空 = 不限
```

`GrpSubmitJobs = 0` 让 Slurm 判定"提交数 >= 0"恒成立，因此 `ntang745` **一个作业都提交不了**。
清掉组里的死作业也救不了 —— 限制的是账号的提交上限，不是组里的数量。
解除需要管理员执行：

```bash
sacctmgr update assoc where account=root user=ntang745 GrpSubmitJobs=20
```

在解除之前，`xzhu021` 是可用的提交账号。

## A/B 设计

| | |
|---|---|
| 代码版本 | `53f80a9`（fork/main），两个臂用**同一份**代码 |
| 唯一变量 | `--enable_opacity_reset` 开 / 关 |
| 帧范围 | 源帧 910..919（prepared 的第 0..9 帧），共 10 帧 |
| 渲染相机 | **2、3** 两个（`RENDER_CAMERAS` 默认值） |
| 准备图里的相机 | 32 个，渲染只取其中两个 |
| DC 开关 | `--first_frame_color_margin 0.01 --dc_floor_projection 0.01`（`DC_FIX=all`） |
| 准备图 | 复用 `lilang_910_1010_taogs_2048/prepared`（100 帧，canvas 2048x1500，点预算 38569） |

两臂除开关外**逐字一致**。

## 共享路径

`hpc2hdd` 是 GPFS，`setfacl` 不支持，只能用组权限。以下路径对 `tonggehuang_team` 组开放：

| 用途 | 路径 | 权限 |
|---|---|---|
| 仓库（`ntang745` 的副本） | `/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS` | 组可读 |
| 准备图（训练期间只读） | `/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048/prepared` | 组可读 |
| Python 解释器（conda env `taogs`） | `/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python` | 组可读可执行 |
| `torch.hub` 缓存（RoMa 权重） | `/hpc2hdd/home/ntang745/.cache/torch` | 组可读 |
| 原始素材 | `/hpc2hdd/home/ntang745/workspace/HiFiHuman` | 组可读 |

家目录 `/hpc2hdd/home/ntang745` 本身是 **`g+x`（仅穿越，不可 `ls`）**，
所以组内用户只能进入上面这些具体路径，看不到家目录里的其他东西。

## 方案 A（标准做法）：克隆仓库到自己的 home

完全独立，不写 `ntang745` 的目录。**本账号已经克隆好了**：

```bash
cd ~/ZXL/TaoGS
git log --oneline -1          # 应该是 53f80a9
```

（下面这行只在换机器时需要）

```bash
git clone https://github.com/aaaaaaaaaaaxi/TaoGS.git ~/ZXL/TaoGS
```

共享的 conda 环境和 `torch.hub` 缓存直接指过去，**不需要自己装环境**：

```bash
export TAOGS_PYTHON=/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python
export TORCH_HOME=/hpc2hdd/home/ntang745/.cache/torch
```

`TORCH_HOME` 是必须的：RoMa 的权重 `roma_outdoor.pth` 在 `torch.hub` 缓存里，
计算节点大概率没有外网，指过去才不会去下载。

提交第一个臂（关）：

```bash
cd ~/ZXL/TaoGS
WORK=lilang_910_920_opreset_off
mkdir -p "$PWD/output/$WORK/logs"
sbatch --parsable --job-name=op910_off --partition=emergency_gpu \
  --gres=gpu:a800:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 \
  --output="$PWD/output/$WORK/logs/pipeline_%j.log" \
  --export=ALL,WORK_NAME=$WORK,FRAME_ST=910,FRAME_ED=920,DC_FIX=all,OPACITY_RESET=0,PREPARED_INPLACE=1,REUSE_PREPARED=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048/prepared,SOURCE=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  scripts/local/pipeline_opacity_reset_ab.sh
```

提交第二个臂（开）：

```bash
cd ~/ZXL/TaoGS
WORK=lilang_910_920_opreset_on
mkdir -p "$PWD/output/$WORK/logs"
sbatch --parsable --job-name=op910_on --partition=emergency_gpu \
  --gres=gpu:a800:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 \
  --output="$PWD/output/$WORK/logs/pipeline_%j.log" \
  --export=ALL,WORK_NAME=$WORK,FRAME_ST=910,FRAME_ED=920,DC_FIX=all,OPACITY_RESET=1,PREPARED_INPLACE=1,REUSE_PREPARED=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048/prepared,SOURCE=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  scripts/local/pipeline_opacity_reset_ab.sh
```

`--export=ALL` 会把上面 `export` 的 `TAOGS_PYTHON` 和 `TORCH_HOME` 一起带进作业。

## 方案 B（已废弃）：直接用 `ntang745` 的仓库

产物写进 `ntang745` 的 `output/`，与"提交和产物都在本账号"的新分工相违，
**不再使用**。`ntang745` 那边那两个组可写的目录
（`output/lilang_910_920_opreset_{off,on}`）留着无害，但不会往里写东西。

## 评测

```bash
cd ~/ZXL/TaoGS
$TAOGS_PYTHON scripts/local/dcfix_eval_fast.py --frames 10 --camera-ids 2 3 --workers 32 \
  --run "off=$PWD/output/lilang_910_920_opreset_off/render" \
  --run "on=$PWD/output/lilang_910_920_opreset_on/render"
```

会打印两臂的全图 PSNR、前景 PSNR、品红像素数，以及逐帧/逐相机的明细。

## 已有参照：免跑的 off 臂校验

`output/lilang_910_1010_taogs_2048_sanitize` 这个 run 用的正是 `DC_FIX=all`
（日志第一行：`fix args: --first_frame_color_margin 0.01 --dc_floor_projection 0.01`），
跑的是源帧 910..1009。它的第 0..9 帧就是本 A/B 里 off 臂的**期望结果**。

这个参照成立，有两件事是核实过的：

1. **两份准备图是同一份。** `lilang_910_1010_taogs_2048/prepared` 与
   `lilang_910_1010_taogs_2048_sanitize/prepared` 的 `visibility.npz`、
   第 0 帧和第 9 帧的 `00.png` 的 md5 完全相同，帧数也相同（100 帧）。
2. **off 臂的训练行为与 sanitize run 一致。** sanitize run 跑在 commit `522428b`，
   本 A/B 跑在 `53f80a9`。这中间只动了 `train.py` 和 `scene/gaussian_model.py`：
   `train.py` 是写 manifest 的元数据函数，和 `--enable_opacity_reset` 的开关及其
   调用点（后者全部由 `args.enable_opacity_reset` 门控，默认关闭）；
   `scene/gaussian_model.py` 是 `reset_opacity()` 里的 `_opacity_static` 守卫和返回值
   （那个 static/dynamic split 从未创建）。所以**关臂的行为与 `522428b` 逐字相同**。

```bash
$TAOGS_PYTHON scripts/local/dcfix_eval_fast.py --frames 10 --camera-ids 2 3 --workers 32 \
  --run "sanitize_910_920=$PWD/output/lilang_910_1010_taogs_2048_sanitize/render" \
  --run "off=$PWD/output/lilang_910_920_opreset_off/render"
```

两者的 PSNR/品红数应该基本一致（差异只来自随机性和续跑边界）。
如果差很多，说明两臂的环境不一致，A/B 就不成立，先查这个再往下走。

### 参照的实测值（帧 0..9 × 相机 2、3）

在参照 run 上直接量出来、用来对照的数：

| | 全图 PSNR | 前景 PSNR | 品红像素 |
|---|---|---|---|
| sanitize run，帧 0..9 × 相机 2、3 | **26.80** | **22.10** | **13,757**（0.0224%） |
| （同样这 10 帧，32 个相机全算） | 29.05 | 21.96 | 148,795 |

⚠️ 这两个数都不是交接卡里那张表的 **30.26 / 22.62 / 35,624**：那张表是
**整个 100 帧** run 的数，这里是 A/B 实际比的那 10 帧。**不要拿两边的数互相对照**，
A/B 的对照基准是上面第一行。

逐帧品红（参照，相机 2、3）：frame 0 173 / 1 6,061 / 2 3,504 / 3 760 / 4 950 /
5 612 / 6 572 / 7 512 / 8 280 / 9 333。

⚠️ 品红并不平均分布在相机上：参照 run 里 cam 1 独占 12.2%（18,161 像素），
cam 2 占 7.9%，cam 3 只有 1.4%。**只看相机 2、3 就只覆盖了全部品红的 9.2%**，
品红信号会明显比 32 相机口径弱；PSNR 的口径变化同样存在，但两个臂之间是同口径，
差值仍可比。

### 一条命令出全部结论

```bash
$TAOGS_PYTHON scripts/local/opreset_ab_report.py --frames 10 --camera-ids 2 3 --workers 32 \
  --off "$PWD/output/lilang_910_920_opreset_off/render" \
  --on  "$PWD/output/lilang_910_920_opreset_on/render" \
  --reference /hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048_sanitize/render
```

它给出三个 run 的汇总表、开关带来的差值、逐帧品红对比、最差相机前景 PSNR，
以及最后的**复现校验**：off 臂与参照 run 的全图/前景 PSNR 差 ≤ 0.30 dB、
品红差 ≤ 15% 才算复现成功——不成功就说明两臂差的不只是开关，先修环境。

⚠️ 参照 run 的 `render/` 对 `xzhu021` 是 `Permission denied`（文件 `-rw-------`、
目录没有组权限）。要比这个参照，得先由 `ntang745` 那边开一次读权限：

```bash
chmod -R g+rX /hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048_sanitize
```

不解锁也不影响 off vs on 的主对比（两臂在同一 clone、同一份准备图、同一套参数，
只差开关）；少的是"绝对数值接回旧表"那座桥。

## 本次提交记录（2026-12-09）

| 臂 | job | 节点 | 产物 |
|---|---|---|---|
| off（`OPACITY_RESET=0`） | 14424734 | gpu1-11 | `output/lilang_910_920_opreset_off/` |
| on（`OPACITY_RESET=1`） | 14424735 | gpu1-35 | `output/lilang_910_920_opreset_on/` |

## 本次 A/B 的结果（2026-12-09）

相机 2、3，帧 0..9：

| run | 全图 PSNR | 前景 PSNR | 品红像素 |
|---|---|---|---|
| off（关） | 26.88 | 22.18 | 15,123 |
| on（开） | **28.38** | **23.70** | **13,592** |
| 参照（sanitize run） | 26.80 | 22.10 | 13,757 |

**开关的净效果**：全图 PSNR **+1.50 dB**、前景 PSNR **+1.52 dB**、
品红 **−1,531 像素（−10.1%）**。

32 个相机全算时同向：+1.28 dB / +1.31 dB / −3,468 像素（−2.0%）。
**开关涨画质、略降品红**；品红那部分在两个口径下量级差别不小
（−10.1% vs −2.0%），因为只看相机 2、3 时品红本来就只剩一小部分。

逐帧品红不是单调的：frame 2 降 2,977、frame 3 降 219、frame 4 涨 255、
frame 6 涨 320、frame 9 涨 1,226。

复现校验（off 臂 vs 参照 run）：全图 PSNR 差 0.08 dB、前景 0.08 dB、
品红差 9.9% → **off 臂复现了参照 run，两臂的差别可以归因于开关**。
32 相机口径下品红差 15.2%（略超 15% 的容差），但其中 53% 集中在 frame 1，
是品红这个"阈值计数"最不稳的一帧。

## DC floor 扫描（2026-12-10）

同一个 on 臂配置（`--enable_opacity_reset` 开），只改 `--dc_floor_projection`：

| DC floor | 全图 PSNR | 前景 PSNR | 品红像素 | 相对 0.01 |
|---|---|---|---|---|
| 0.01（基线） | 28.38 | 23.70 | 13,592 | — |
| **0.05** | **28.44** | **23.77** | 12,907 | PSNR +0.06 dB，品红 −5.0% |
| 0.16 | 28.34 | 23.63 | 11,606 | PSNR −0.04 dB，品红 −14.6% |
| 0.30 | 28.31 | 23.60 | **10,344** | PSNR −0.07 dB，品红 **−23.9%** |

（相机 2、3，帧 0..9。基线是 on 臂本身。）

结论和预期不一样：**抬 DC floor 的画质代价比想象的小得多**。0.30 相对 0.01 只掉
0.07 dB 全图 / 0.10 dB 前景，品红却少了 24%；之前估的"38% 的点绿通道低于品红门槛、
抬到 0.2 会把红衣冲淡"在 PSNR 上并没有兑现成明显的损失。

所以值不值得取更高，取决于品红权重多少：
- **0.05**：两个指标都略好，是免费的；
- **0.16~0.30**：用 ≤0.1 dB 换 15%~24% 的品红。

留个记录：品红集中在 frame 1（0.01 时 6,532 个，占总量近一半）和 frame 9；
0.16 把 frame 9 从 1,472 压到 393、frame 2 从 1,606 压到 497，但 frame 1 几乎没动
（6,016）。**frame 1 的品红不是 floor 能压掉的**——那一帧的绿通道本来就高过门槛。

## 点数不能砍：砍一半 PSNR 更差、品红更多（2026-12-11）

灰臂（`--init_color_gray` + `--enable_opacity_reset`）上只改点数，`POINTS=20000`：

| 臂 | 点数 | 全图 PSNR | 前景 PSNR | 品红像素 |
|---|---|---|---|---|
| **grey-38.5k（自动档）** | 38,569 | **28.67** | **23.99** | **12,761** |
| grey-20k（固定档） | 20,000 | 28.15 | 23.34 | 16,044（**+25.7%**） |

点数砍一半 → PSNR −0.52 dB（前景 −0.65），品红 **+25.7%**。
分帧：frame 0、2~8 的品红几乎减半（6,900 → 3,358），但 frame 1 +78%、frame 9 +852%。

**点级品红率两臂几乎一样**（外观 frame 1 训完：4.37% vs 4.46%），绝对数少一半纯粹因为点少。
变的是**单个品红点盖多大屏**：frame 1 相机 2 渲染品红 3,111 px / 95 个确认点 = 32.7 px/点
对 5,141 px / 50 个点 = 102.8 px/点，**覆盖面积 ×3.1**。

所以**"过采样造成品红"这个假设不成立**，省算力这条路是反方向的：点数应该留在自动档 38,569。

## DC floor 在灰臂上是反效果（2026-12-11）

灰臂上只改 `--dc_floor_projection`（其余逐字相同，都是 38,569 点）：

| DC floor | 全图 PSNR | 前景 PSNR | 品红像素 |
|---|---|---|---|
| **0.01（保持）** | **28.67** | **23.99** | **12,761** |
| 0.30 | 28.15 | 23.55 | 18,280（**+43.3%**） |

这和 on 臂上的结论**相反**（on 臂 0.30 是品红 −23.9%、代价 0.07 dB）。
原因：**优化器用高阶 SH 把 floor 绕过去了**。

frame 1、相机 2 的"确认品红点"（视角判据品红且落在品红像素上）：

| 臂 | 确认点数 | 其中 SH 驱动 | DC 绿中位数 | SH 对绿的贡献 | 总绿中位数 |
|---|---|---|---|---|---|
| floor 0.01 | 95 | 22（23%） | 0.2288 | −0.0125（−3.2/255） | 0.1086 |
| floor 0.30 | 336 | 336（**100%**） | 0.3023（正好贴在 floor 上） | **−0.3000（−76.5/255）** | **0.0000** |

floor 把 DC 绿抬到 0.3023，优化器就用 SH 的 −0.30 把总绿补回 0 —— floor 被完全绕过，
而且绕得更狠：点级品红率从 4.37% 涨到 6.72%，frame 1/2/9 变差（frame 1 5,571 → 9,948）。

所以 **DC floor 是错的杠杆**：它只约束 DC，管不住总绿。要治品红得给**总绿**
（DC + 完整 SH 求值之后）加下限，也就是限制绿通道高阶 SH 系数的幅度 —— **这个还没实现**。

顺带：floor 0.30 臂里邻居 DC 蓝通道中位数 0.359（floor 0.01 臂是 0.274），蓝更饱和，
红蓝混合更容易凑齐 R>90 且 B>90。

## 点数预算：`POINTS` 的三种写法（2026-12-10）

点数买的是像素不是点，所以点数不是常数，是跟着画布走的：参考画布 1920x1080 上
20000 点，换到 2048x1500 的画布（内容框 2048x1500 vs 参考的 1475x1080，面积比
1.9284）就该是 38569 点。流水线的 `POINTS` 现在有三种写法：

| `POINTS` | 含义 | 这份准备图上算出来的数 | 传给 train.py 的开关 |
|---|---|---|---|
| 空 / `auto` | 20000 点按内容框缩放 | **38569** | 不传，train.py 自己按同一套函数算 |
| `base:N` | 同上，但基准是 N | `base:30000` → **57853** | `--point_budget_base 30000` |
| `N` | 固定 N 点，不管画布 | `20000` → **20000** | `--edgs_fps_target_points 20000 --densify_target_points 20000` |

写 `base:N` 而不是直接把缩放后的数写死，是为了让 train.py 保留"这个预算是按画布
算出来的"这件事：它知道预算是自动来的，种子不够时才会退而保留全部种子，而不是
当成一个硬指标。

三处数字是一致的，因为走的是同一个函数：
- `utils/point_budget.py:resolve_point_budget()` 是唯一的算法；
- train.py 的 `resolve_auto_point_budget()` 和流水线的
  `scripts/local/resolve_point_budget.py` 都调它，读的是同一个
  `image_white/transforms.json`；
- 流水线把算出来的数写进 `ab_arm.txt` 的 `points_resolved=`，训练结束后再和
  `run_manifest.json` 里的 `point_budget` 对一次，对不上会打 WARNING。

自动那档的数是**预处理之后**才算得出来的（要读准备图的画布），所以它出现在
流水线日志的 `[1/3]` 之后，而不是脚本开头。

续跑保护也跟着变严了：同一个 run 目录，`points=` 请求不同直接退出；请求相同
但算出来的 `points_resolved` 不同（比如准备图换了画布）也退出。

## 坑

- `DC_FIX` 只能是 `all` / `margin` / `floor` 之一。`margin,floor` 这种写法会被
  `--export` 的逗号切坏。
- **重新提交作业时必须显式带上 `TAOGS_PYTHON` 和 `TORCH_HOME`。** 脚本在
  `TAOGS_PYTHON` 为空时会回退到 `conda activate taogs`，而那个环境在
  `ntang745` 那边，这个账号根本没有 → 作业在 **2 秒**后就以
  `EnvironmentNameNotFound: Could not find conda environment: taogs` 挂掉。
  `--export=ALL` 只带**当前 shell** 的环境，所以 `export` 过再提交才算数，
  换个终端或者让别的会话代提就会漏掉。`TORCH_HOME` 同理：RoMa 的权重在
  `ntang745` 的 torch.hub 缓存里，漏了会去下载，而计算节点大概率没有外网。
  一次性提交可以用 `--export=ALL,TAOGS_PYTHON=...,TORCH_HOME=...,...` 写死。
- `PREPARED_INPLACE=1` 时训练只读地复用准备图，不会重新跑 CoTracker 预处理，
  也就**不需要** `third_party/co-tracker`（它没进 git，克隆的仓库里没有）。
  预处理重跑会因为元数据不一致而报错。
- 两个臂的 `WORK_NAME` 必须不同。脚本会写 `output/<WORK_NAME>/ab_arm.txt` 记录臂，
  启动时如果发现目录里的臂和当前开关不一致就直接退出。
  这是为了防止第二个臂接着第一个臂的 checkpoint 跑，训出开关同时开又关的模型。
- 作业要能续跑：中断后用**同样的** `WORK_NAME` 和 `OPACITY_RESET` 重新提交即可，
  脚本会从已有的 checkpoint 接着跑。
- 同一个 run 目录同时只能有一个作业在写。脚本会在目录上加一把 `flock` 锁，
  第二个作业会直接退出并提示 "another job is already writing"。
  作业结束后内核自动释放，所以续跑不受影响。这条是为了防止
  另一个账号的提交和 `ntang745` 自己的提交写进同一个目录。
- 登录节点没有 GPU，`nvidia-smi` 会报 command not found；脚本把它当成警告而不是错误。
- **计算节点的镜像不一定一样**：`gpu1-11` 上没有 `git`，落在那台节点的作业日志里
  `git commit:` 会是 `unknown`，`run_manifest.json` 的 `code` 字段全是 null。
  git 在 `train.py` 里只用来写元数据，不影响训练本身；但"两个臂跑的是同一份代码"
  要靠**有 commit 的那个臂的 manifest** 加上同一个 clone 目录来判断，不能只看
  没有 commit 的那个臂的 manifest。
- `GrpSubmitJobs` 的限制随时可能变化，提交前可以先查一眼：
  ```bash
  sacctmgr -n show assoc where user=xzhu021 format=Account,User,QOS,GrpSubmitJobs
  ```
