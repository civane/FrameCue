# 四张 H20 的五帧选帧 Pilot

第一批建议用 DAVIS 的 `camel` 和 `breakdance`。每条原片各跑 Uniform-5、MLLM-Direct-5、Manual-5 和 DP-5，共 8 条。固定 seed 42、Anime、81 帧、832×480、16 fps、40 步、CFG 5、正向分段双端。每张卡运行一个方法并依次处理两个视频。相同帧号复用同一张锚点图，相同区间复用同一句动作描述。每段沿用同一 seed。默认使用已经分配给当前进程的前四张可见卡；无需 torchrun。

**准备运行环境。** 在仓库根目录操作，使用与 CUDA 匹配的 torch、torchvision、FlashAttention 和仓库 requirements.txt，FFmpeg 需支持 libx264，并有 ffprobe。需要可在同一台机器上启动 4 个 Wan 进程的主机内存。已有权重直接用 `--checkpoint` 指向 Wan2.2-I2V-A14B 根目录，缺权重可运行 `python download_weights.py`。DP 用 DINOv2-base 和 torchvision RAFT-Large 的默认预训练权重，可通过 `plan --dino /path/to/local/dinov2-base` 使用本地 DINO 目录；离线使用时也需预缓存 torchvision 的 RAFT 权重。

可先独立验证 H20 运行环境、Wan 权重目录、四张可见卡的空闲显存和 H.264 编码器：

```bash
python pilot5/run.py preflight --checkpoint /path/to/Wan2.2-I2V-A14B
```

**1. 下载原片并准备选帧图。** 在仓库根目录运行下面一条命令。它从 [DAVIS 官方 TrainVal 480p 包](https://davischallenge.org/davis2017/code.html) 按需读取 camel 和 breakdance 的 F0–F80，按 ZIP 成员 CRC 校验后保存到当前项目的 `data/DAVIS/JPEGImages/480p/<case>/`，随后生成选帧图。重复执行会复用通过校验的帧。默认从 0 开始，可用 `--start`、`--cases` 指定其他片段；运行结果写入 `outputs/pilot5/`。

```bash
python pilot5/prepare.py source --download
```

已有完整 DAVIS 目录时可用 `python pilot5/prepare.py source --davis /path/to/DAVIS`。服务器无法读取 HTTP Range 时，可先下载官方 ZIP 或从其他机器拷贝，用 `python pilot5/prepare.py source --archive /path/to/DAVIS-2017-trainval-480p.zip` 离线提取。

每条视频产生 `source/candidates.jpg`（21 个带编号的可选帧）和完整源帧。**生成前分别锁定两份选择**：

- Manual：人工看原片，从候选位置选 5 帧，保存为该视频目录下的 `manual.json`。
- MLLM-Direct：给一个独立的多模态模型一次 `source/candidates.jpg`。使用提示「请选择含 F0、F80 在内的五帧，让后续仅看相邻两端的正向视频生成尽量还原原片动作。输出五个递增的整数帧号。」将返回的 JSON 数组保存为 `mllm.json`，另行记录模型版本。两位选帧者均只看原片。

两份文件的格式均为五个整数的 JSON 数组。不要把上轮舞者的帧号填入新视频。

**2. 算 DP 并准备共享输入。**

```bash
python pilot5/prepare.py plan
```

DP 用 81 帧的 DINOv2 CLS 距离和 RAFT 累计光流，权重各 0.5。在 4 帧网格上固定 5 个锚点，最小化四个区间的最大跨度。运行后每个 case 得到 `selection.json`、`motion.json` 和 `anchors/`。保留原有外部图像编辑步骤：

- 用 ImageGen 把所选帧的**并集**转成 Anime PNG，命名为 `anchors/00.png`、`anchors/20.png` 等。每张 832×480；以对应实拍帧定姿势、取景和人物位置，以风格化 F0 定色板、角色和勾线。每个帧号只生成一次。
- 查看每个原片区间，在 `motion.json` 填一句英文动作描述，写明动作先后及镜头运动。生成器统一追加 Anime 风格句。该文件以区间命名，保证不同方法遇到同一区间时条件一致。
- 输入文件保存在服务器。Git 只追踪代码。本入口不调用收费图像或多模态 API。

**3. 校验输入并开始四卡推理。**

```bash
python pilot5/run.py check
CUDA_VISIBLE_DEVICES=0,1,2,3 python pilot5/run.py run --checkpoint /path/to/Wan2.2-I2V-A14B
```

两条命令默认选择 camel 与 breakdance、seed 42。只运行其中一条可加 `--cases camel`。check 校验源帧哈希、四份选帧、锚点尺寸和全部区间 prompt，打印待评视频数和去重后的区间数。run 再校验权重、可见 GPU，并将各方法日志写到 `outputs/pilot5/<方法>.log`。失败可用原命令续跑。片段按输入哈希、区间、prompt、seed、权重路径及代码指纹缓存，跨进程共享，完成后逐段校验。权重路径应对应固定版本；如就地更换权重请改用新的输出根目录。

每个 case 的 `runs/42/comparison.mp4` 保留完整 81 帧。第一行是原片、Uniform、MLLM，第二行是原片、Manual、DP。方法各自的目录中有 `video.mp4` 和 `run.json`。评估关键事件时，分开标注外部锚点与 Wan 生成的中间帧。

### P1 text controls (optional, separate from the five-anchor pilot)

Use the **original** dance-twirl Anime L1 F0 PNG. The runner verifies its SHA-256,
loads only that image, and fixes seed 42, 81 frames, 832×480, 16 fps, 40 steps,
CFG 5 and pure-noise initialization. Place the PNG on the GPU host first.
From the repository root:

```bash
python pilot5/prompt_controls.py check --anchor /path/to/ref00.png
python pilot5/prompt_controls.py run --anchor /path/to/ref00.png
```

Select individual runs with `--cases`, set `--checkpoint` if needed, and use
`CUDA_VISIBLE_DEVICES` to assign a free GPU to each process. Each completed
clip and its exact prompt are in `outputs/prompt-controls/<case>/`.
The four static-camera clips cross grounded/jumping with first facing screen
left/right. Compare ground-left-static with ground-left-pan for camera motion.
Compare ground-left-pan with ground-left-pan-detail for the extra description of
the ribbons and planter, which comes from later source frames.

Score the jump by consecutive visible frames with both feet airborne; keep
occluded feet unscored. Score the first profile using nose and shoulders.
For camera pan, inspect median horizontal forward flow on stationary scenery
across consecutive frames (rightward flow is positive for a left pan).
For the detail pair, score presence, then compare planter location at matched
action phase and timing of the first back view with the source. Exclude the
input F0. Report each matched contrast; all clips here use a single seed.
