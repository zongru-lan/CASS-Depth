# CASS-Depth

面向铁路场景的单目深度估计。Stage A 学习相对深度，Stage B 将相对深度恢复为米制深度。CASS 根据稀疏 LiDAR 的置信度为监督加权。

## 获取项目

GitHub 仓库包含代码、OSDaR23 预处理脚本和本说明。运行前，将本地数据、模型权重和历史检查点按下表放入项目目录。`models/`、`experiments/`、`paper/` 和 `data/OSDaR23/train_data/` 为本地目录。

## 项目目录

| 路径 | 内容 |
| --- | --- |
| `code/` | 训练、评估、单图推理、方法图、基线可视化和 PPT 表格。两版原始米制深度训练脚本保存在 `code/archive/`。 |
| `models/Depth-Anything-V2-Small-hf/` | 本地基础模型及图像预处理配置。 |
| `models/ckpt/` | 单图推理默认使用的 CASS 检查点。 |
| `models/checkpoints/` | DepthPro、DA-V2 Metric、ZoeDepth 和 UniDepth 的微调权重。 |
| `data/OSDaR23/train_data/` | 已处理的 RGB、深度、训练和验证划分、可视化和统计。深度 PNG 为 uint16，单位是厘米。 |
| `experiments/` | Stage A/B、消融、评估、可视化及其原始配置、日志和权重。新训练与评估默认写入 `experiments/new_runs/`。 |
| `paper/` | 论文 `CASS-Depth.pdf` 和现有 PPT 素材。 |

`models/ckpt/` 与 `experiments/runs_Stage_B/best_metric_model/` 各自保留了版本不同的米制深度头。复查历史实验时使用该实验目录下的检查点。

## 常用命令

以下命令从项目根目录运行。核心脚本依赖 PyTorch、Transformers、PEFT、OpenCV、NumPy、Pillow 和 tqdm。基线可视化还需要相应的基线模型依赖及其基础权重。原始数据预处理需要 Open3D。在这台机器上，可用已有的 `gigaslam` Conda 环境运行单图推理和制图脚本。

**单图推理**

```bash
stem=$(head -n 1 data/OSDaR23/train_data/splits/val.txt)
python code/infer_single.py \
  --image "data/OSDaR23/train_data/rgb/${stem}.png" \
  --output depth_vis.jpg
```

**Stage A 和 Stage B 训练**

```bash
python code/train_depth_anything_lora.py \
  --model_name models/Depth-Anything-V2-Small-hf

python code/train_depth_anything_lora_metric_v4.py \
  --model_name models/Depth-Anything-V2-Small-hf \
  --resume_ckpt experiments/runs_Stage_A/final_model
```

第二条命令使用历史 Stage A 权重。要接续新训练的 Stage A，把 `--resume_ckpt` 指到新运行生成的 `final_model`。历史实验的超参数见各运行目录中的 `config.json`。

**评估完整 Stage B**

```bash
python code/eval_precise_metric_v4.py \
  --model_name models/Depth-Anything-V2-Small-hf \
  --lora_path experiments/runs_Stage_B_ablation/full/best_metric_model
```

**制图与预处理**

```bash
python code/export_framework_stages_from_ckpt.py
python code/generate_cass_ppt_visualization.py
python code/generate_ppt_tables.py
python data/OSDaR23/generate_depth_training_data.py --data-root /path/to/raw/OSDaR23
```

制图脚本默认输出到 `paper/ppt_assets/`。预处理命令将 `train_data/` 写入所指定的原始数据目录。

## 旧路径对应

| 旧位置 | 新位置 |
| --- | --- |
| `CASS-Depth/Depth-Anything-V2-Small-hf/`、`CASS-Depth/ckpt/` | `models/` 下的同名目录 |
| `CASSDepthNet/checkpoints/` | `models/checkpoints/` |
| `CASSDepthNet/OSDaR23/` | `data/OSDaR23/` |
| `CASSDepthNet/runs_Stage_*`、`eval_*`、`visualizations_baselines_finetuned/` | `experiments/` 下的同名目录 |
| `CASSDepthNet/*.py`、`CASSDepthNet/scripts/generate_ppt_tables.py` | `code/` |

历史运行配置中的路径用于记录当时的运行环境。复用命令时按上表替换数据、检查点和输出路径。
