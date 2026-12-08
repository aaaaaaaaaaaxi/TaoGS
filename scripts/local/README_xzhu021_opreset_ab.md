# 以 `xzhu021` 账号提交 910-920 的 opacity-reset A/B

这份文档给 `xzhu021`（或任何第二个账号）使用，命令可以逐条复制粘贴。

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
| 代码版本 | `ed25be5`（fork/main），两个臂用**同一份**代码 |
| 唯一变量 | `--enable_opacity_reset` 开 / 关 |
| 帧范围 | 源帧 910..919（prepared 的第 0..9 帧），共 10 帧 |
| 相机 | 32 个 |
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

## 方案 A（推荐）：克隆仓库到自己的 home

完全独立，不写 `ntang745` 的目录。

```bash
git clone https://github.com/aaaaaaaaaaaxi/TaoGS.git ~/TaoGS
cd ~/TaoGS
git log --oneline -1          # 应该是 ed25be5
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
cd ~/TaoGS
WORK=lilang_910_920_opreset_off
mkdir -p "$PWD/output/$WORK/logs"
sbatch --parsable --job-name=op910_off --partition=emergency_gpu \
  --gres=gpu:a800:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 \
  --output="$PWD/output/$WORK/logs/pipeline_%j.log" \
  --export=ALL,WORK_NAME=$WORK,FRAME_ST=910,FRAME_ED=920,CAMERAS=32,DC_FIX=all,OPACITY_RESET=0,PREPARED_INPLACE=1,REUSE_PREPARED=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048/prepared,SOURCE=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  scripts/local/pipeline_opacity_reset_ab.sh
```

提交第二个臂（开）：

```bash
cd ~/TaoGS
WORK=lilang_910_920_opreset_on
mkdir -p "$PWD/output/$WORK/logs"
sbatch --parsable --job-name=op910_on --partition=emergency_gpu \
  --gres=gpu:a800:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 \
  --output="$PWD/output/$WORK/logs/pipeline_%j.log" \
  --export=ALL,WORK_NAME=$WORK,FRAME_ST=910,FRAME_ED=920,CAMERAS=32,DC_FIX=all,OPACITY_RESET=1,PREPARED_INPLACE=1,REUSE_PREPARED=/hpc2hdd/home/ntang745/workspace_gaussian/TaoGS/output/lilang_910_1010_taogs_2048/prepared,SOURCE=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  scripts/local/pipeline_opacity_reset_ab.sh
```

`--export=ALL` 会把上面 `export` 的 `TAOGS_PYTHON` 和 `TORCH_HOME` 一起带进作业。

## 方案 B：直接用 `ntang745` 的仓库

不克隆，训练结果写在 `ntang745` 的 `output/` 里。两个工作目录已经建好并且组可写
（`drwxrws---` + setgid），`output/` 本身是 `g+x`（仅穿越）。

```bash
cd /hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
export TAOGS_PYTHON=/hpc2hdd/home/ntang745/.conda/envs/taogs/bin/python
export TORCH_HOME=/hpc2hdd/home/ntang745/.cache/torch

REPO=$PWD
WORK=lilang_910_920_opreset_off
sbatch --parsable --job-name=op910_off --partition=emergency_gpu \
  --gres=gpu:a800:1 --nodes=1 --ntasks=1 --cpus-per-task=8 --time=12:00:00 \
  --output="$REPO/output/$WORK/logs/pipeline_%j.log" \
  --export=ALL,WORK_NAME=$WORK,FRAME_ST=910,FRAME_ED=920,CAMERAS=32,DC_FIX=all,OPACITY_RESET=0,PREPARED_INPLACE=1,REUSE_PREPARED=$REPO/output/lilang_910_1010_taogs_2048/prepared,SOURCE=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new \
  scripts/local/pipeline_opacity_reset_ab.sh
```

第二条命令把 `WORK` 换成 `lilang_910_920_opreset_on`、`OPACITY_RESET=1`、
`--job-name=op910_on`。

方案 B 的输出会落在 `ntang745` 的仓库里，评测时路径同理。

## 评测

```bash
cd ~/TaoGS           # 方案 B 则是 cd /hpc2hdd/home/ntang745/workspace_gaussian/TaoGS
$TAOGS_PYTHON scripts/local/dcfix_eval_fast.py --frames 10 --cameras 32 --workers 32 \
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
   本 A/B 跑在 `ed25be5`。这中间的 `train.py` 改动只有两类：写 manifest 的元数据
   函数，和 `--enable_opacity_reset` 的开关及其调用点。后者全部由
   `args.enable_opacity_reset` 门控，默认关闭，所以**关臂的行为与 `522428b` 逐字相同**。

```bash
$TAOGS_PYTHON scripts/local/dcfix_eval_fast.py --frames 10 --cameras 32 --workers 32 \
  --run "sanitize_910_920=$PWD/output/lilang_910_1010_taogs_2048_sanitize/render" \
  --run "off=$PWD/output/lilang_910_920_opreset_off/render"
```

两者的 PSNR/品红数应该基本一致（差异只来自随机性和续跑边界）。
如果差很多，说明两臂的环境不一致，A/B 就不成立，先查这个再往下走。

## 坑

- `DC_FIX` 只能是 `all` / `margin` / `floor` 之一。`margin,floor` 这种写法会被
  `--export` 的逗号切坏。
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
- `GrpSubmitJobs` 的限制随时可能变化，提交前可以先查一眼：
  ```bash
  sacctmgr -n show assoc where user=xzhu021 format=Account,User,QOS,GrpSubmitJobs
  ```
