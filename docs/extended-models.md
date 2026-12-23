# 扩展模型与多模型融合

## 选模型

如果希望去掉主唱、保留和声，先试 `bs-karaoke-anvuew` 与 `bs-karaoke-frazer-becruily`。去掉所有人声时可对照已有的 `leap-xe-voc` 和直接预测伴奏的 `large-v2-inst`。不同模型的主唱、人声、伴奏语义见下表。

| 预设 | 预测 | 架构 | 块长（采样点） / overlap |
|---|---|---|---|
| `bs-karaoke-anvuew` | 主唱 | BS 62 带 | 640000 / 4 |
| `bs-karaoke-frazer-becruily` | 主唱 | BS 62 带 | 882000 / 4 |
| `mel-karaoke-gabox` | 主唱 | Mel 60 带 | 485100 / 8 |
| `mel-karaoke-gabox-aufr` | 主唱 | Mel 60 带，小型掩码头 | 352800 / 1 |
| `mel-karaoke-becruily` | 主唱与伴唱混音，双头 | Mel 60 带 | 485100 / 8 |
| `leap-xe-inst` | 伴奏 | BS 90 带 | 881559 / 2 |
| `leap-inst`、`leap-voc` | 分别为伴奏、人声 | BS 62 带 | 881559 / 2 |
| `revive-2`、`revive-3e` | 人声 | BS 62 带，dim 512 | 485100 / 2 |
| `resurrection-inst` | 伴奏 | BS 62 带，hop 441 | 749259 / 2 |
| `resurrection-voc` | 人声 | BS 62 带，hop 512 | 785920 / 2 |
| `resurrection-2-voc` | 人声 | BS 62 带，16 层 | 881559 / 2 |
| `anvuew-ft1` | 人声 | BS 62 带 | 960000 / 4 |
| `large-v2-inst` | 伴奏 | BS 62 带，12 + 4 层 | 960000 / 4 |
| `mel-gabox-fv7z-inst` | 伴奏 | Mel 60 带 | 485100 / 2 |
| `mel-big-beta7` | 人声 | Mel 60 带，8 层 | 676935 / 2 |
| `mel-kim-ft2` | 人声 | Mel 60 带 | 485100 / 2 |

主唱或人声写到 `vocals.wav`，对应的伴唱混音（和声加伴奏）或伴奏写到 `instrument.wav`。单头的另一轨由混音减去预测得到。双头分别使用网络输出，二者相加可能与原混音有差异。Large v2 在主干 RMSNorm 之后运行掩码头内四组时频 Transformer 和第二次 RMSNorm，保留 DC。其专用 forward 与普通 16 层 BS 不互换。

## 准备与运行

从仓库根目录执行。扩展权重从原作者或镜像的固定修订下载，未发布到 Ancha Releases。下载助手只需要 Python 3 和 curl，转换与推理都在 Rust 中完成。可在 [预设表](../configs/extended-presets.json) 查找下载地址、许可标注和 SHA-256。转换会再次检查原始 checkpoint 和模型结构，拒绝混用同形状的另一份权重，也不能用 `--config` 覆盖这些固定预设。自定义模型请另取 ID。

```bash
cargo build --release --features convert --locked
python3 scripts/download-presets.py bs-karaoke-anvuew bs-karaoke-frazer-becruily
for id in bs-karaoke-anvuew bs-karaoke-frazer-becruily; do
  target/release/ancha convert "models/$id.ckpt" --preset "$id" --output "models/$id"
  target/release/ancha separate audio/song.wav --model "models/$id" --output "outputs/$id"
done
```

用 `python3 scripts/download-presets.py -h` 查看完整列表。下载助手复用已校验的文件，转换命令要求输出目录尚不存在。原有的 `leap-xe-inst` 现在也校验固定版本。大模型在转换时需要同时容纳权重、转换副本和加载缓冲，请逐个处理。

经典 MDX 直接读取 ONNX，执行 `bash scripts/download-models.sh mdx` 获取七个模型。新增三项如下，均为 44.1 kHz、hop 1024、256 帧。

| 文件 | 预测 | FFT | 频点 | 补偿 |
|---|---|---:|---:|---:|
| `UVR-MDX-NET-Inst_HQ_4.onnx` | 伴奏 | 5120 | 2560 | 1.019 |
| `UVR-MDX-NET-Inst_HQ_5.onnx` | 伴奏 | 5120 | 2560 | 1.010 |
| `UVR-MDX-NET-Voc_FT.onnx` | 人声 | 7680 | 3072 | 1.021 |

## 融合已有结果

传入原始音频和至少两个分离目录。程序从第一份报告恢复切片范围，核对每份报告的输入 PCM 摘要、任务、采样率、声道数和长度。各目录应保留原始 WAV，程序不能从报告判断同长度 WAV 是否被手工编辑过。输出目录必须是新目录。

```bash
target/release/ancha ensemble audio/song.wav \
  --run outputs/bs-karaoke-anvuew --run outputs/bs-karaoke-frazer-becruily \
  --method avg --weights 3,2 --stem vocals --output outputs/karaoke-blend
```

- `avg` 默认等权，按 `--run` 顺序归一化非负权重。示例的 3 比 2 仅演示参数。
- `min-fft` 和 `max-spec` 在每声道、每帧、每个频点选择幅度最小或最大的复数系数，保留所选系数的相位。幅度相等时保留第一个。它们可能引入音乐噪声。
- `band-avg` 用 `--band-weights profile.json` 指定各模型逐频点的非负权重。JSON 包含 `task`（`all_vocals` 或 `lead_vocals`）、`stem`（`vocals` 或 `instrument`）和 `models`（模型 ID 到 1025 个数字的映射，按 DC 到 Nyquist 排列）。每个频点总权重必须大于零，运行时按频点归一化。模型 ID 必须一一匹配。
- 三种频域方法用 2048 点周期 Hann 窗、hop 512、中心反射填充。分块计算频谱，内存仍包含每个成员的一轨完整双声道 PCM。频域方法至少需要 1025 个采样点。
- `--stem` 指定实际融合的一轨，默认 `vocals`。即使成员为双头，融合后的另一轨也由原混音减出。输出包含两份 WAV 和记录成员、权重与任务的 `run.json`。

### ugamii 七模型 v15

作者在 [Multisong #11136](https://mvsep.com/quality_checker/entry/11136) 公布了逐频点融合方案。以下流程复用作者提供的系数。先按上文准备五个扩展成员，再按[使用说明](usage.md)准备已有的 `leap-xe-voc` 和 `deux`。系数导出需要 Python、NumPy 和 SoundFile。助手验证作者脚本的 SHA-256 后执行其中的系数解码函数。导出只需一次。

```bash
mkdir -p NO_TRACK/ugamii
curl -fL https://raw.githubusercontent.com/ugamii/ugamii-vocal-ensemble/0d97044f42a43399af9ad942e614459dea04d317/ensemble.py \
  -o NO_TRACK/ugamii/ensemble.py
python3 scripts/prepare-ugamii.py NO_TRACK/ugamii/ensemble.py

# Bash。固定相同输入与 overlap，保留各模型自己的默认块长。
runs=()
for id in resurrection-voc resurrection-2-voc leap-voc leap-xe-voc anvuew-ft1 deux mel-kim-ft2; do
  target/release/ancha separate audio/song.wav --model "models/$id" --overlap 2 --output "outputs/$id" || break
  runs+=(--run "outputs/$id")
done
target/release/ancha ensemble audio/song.wav "${runs[@]}" --method band-avg \
  --band-weights models/ugamii-v15.json --output outputs/ugamii-v15
```

该流程没有复测作者的 100 首歌曲。分块、音频解码与参考工程的实现可能有差异。不要将榜单上的 SDR 作为本地实测值，也不要将普通平均等同于训练过的融合器。
