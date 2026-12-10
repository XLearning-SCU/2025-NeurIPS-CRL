# CRL 官方算法复现说明

## 1. 项目信息与复现范围

- 论文：Conditional Representation Learning for Customized Tasks（NeurIPS 2025）
- 官方仓库：https://github.com/XLearning-SCU/2025-NeurIPS-CRL
- 小组仓库：https://github.com/w-lucky52/SBO-CRL
- 复现分支：`baseline`
- 已完成：Clevr4-10k 四个条件（color、shape、texture、count）下 CLIP 与 CLIP+CRL 的聚类和 1/5/10-shot 分类实验、Cards。
- 暂未复现：其他视觉语言模型及图像检索实验。

## 2. 已验证的本地实验环境

| 配置 | 实际版本或型号 |
|---|---|
| 操作系统 | Windows 11 |
| GPU | NVIDIA RTX 4060 Laptop GPU（8 GB） |
| Python | 3.10.22 |
| PyTorch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| PyTorch CUDA Runtime | 12.6 |
| CLIP | OpenAI CLIP ViT-B/32 |
| NumPy | 1.26.4 |
| scikit-learn | 1.5.2 |
| SciPy | 1.13.1 |
| 数据集 | Clevr4-10k（10531 个样本） |

以上为本地成功运行时记录的版本。尚未在其他电脑的全新环境中验证完整安装过程。

## 3. 环境安装

以下命令适用于 Windows Anaconda Prompt。组员需具备 Git 和 Conda，并具有小组仓库的访问权限。

```cmd
git clone https://github.com/w-lucky52/SBO-CRL.git
cd SBO-CRL
git switch baseline
conda create -n crl python=3.10 -y
conda activate crl
```

### 3.1 安装 PyTorch 和 torchvision

对于兼容 CUDA 12.6 的 NVIDIA GPU，可尝试安装本地复现所使用的版本：

```cmd
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

上述版本的在线安装包可用性尚未重新核验。如果安装失败，请参考 https://pytorch.org/get-started/locally/ 选择与自己的 Python、显卡和驱动兼容的 PyTorch/torchvision 组合，并记录实际版本。仅使用缓存进行聚类与分类也可以采用 CPU 版本。

```cmd
python -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

### 3.2 安装其余 Python 依赖

在仓库根目录执行：

```cmd
python -m pip install -r requirements-baseline.txt
```

该清单保留了本地环境的普通依赖版本，移除了本地路径形式的 CLIP 以及单独安装的 PyTorch、torchvision 和无关的 torchaudio。不同平台如遇到安装冲突，应记录调整后的版本。

### 3.3 安装 OpenAI CLIP

```cmd
python -m pip install git+https://github.com/openai/CLIP.git
```

如果 Git 克隆失败，可从 https://github.com/openai/CLIP/archive/refs/heads/main.zip 下载官方源码，解压后进入包含 `setup.py` 的目录，执行 `python -m pip install .`，然后返回小组仓库目录。本次复现使用了这一源码安装方式；未记录 CLIP 源码的精确提交哈希。

### 3.4 验证环境

```cmd
python -m pip check
python -c "import torch, torchvision, clip, numpy, sklearn, scipy, PIL, tqdm, munkres; print('All imports successful')"
python -c "import torch, clip; model, _ = clip.load('ViT-B/32', device='cuda:0' if torch.cuda.is_available() else 'cpu'); print('CLIP loaded')"
```

首次加载模型会下载权重。`torch.jit.load` 的 FutureWarning 在本次实验中没有阻止运行。

## 4. 数据集准备

数据集主页：https://www.robots.ox.ac.uk/~vgg/data/clevr4/

下载 Clevr4-10k 并解压到仓库外的目录。例如：

```text
C:\AI_Projects\CRL_Datasets\
  clevr_4_10k_v1\
    clevr_4_annots.json
    images\
```

`--data_path` 应指向 `clevr_4_10k_v1` 的上一级目录。以下示例使用 `C:\AI_Projects\CRL_Datasets`，其他成员需要替换为自己的路径。

## 5. 特征提取与实验运行

从仓库根目录进入实验模块：

```cmd
cd "Clustering & Few-shot"
```

### 5.1 图像及文本特征提取

以 color 为例：

```cmd
python image_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion color
python text_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion color
```

将 `--criterion` 分别替换为 `shape`、`texture`、`count` 即可生成其他条件的特征。单 GPU 环境使用 `--gpu 0`。生成文件位于 `data/clevr4/`。

### 5.2 聚类实验

```cmd
python -u sim_embedding.py --gpu 0 --dataset clevr4 --criterion color > color_clustering_baseline.log 2>&1
```

对四个条件分别运行；脚本对随机种子 0 至 19 计算结果并输出平均 NMI、ACC、ARI。

### 5.3 Few-shot 分类实验

```cmd
python -u linear_probe.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion color --shots 10 > color_fewshot10_baseline.log 2>&1
```

也可在 Anaconda Prompt 中一次执行四条件、三种 shot 设置（交互式 CMD 使用单个 `%`）：

```cmd
for %c in (color shape texture count) do for %s in (1 5 10) do python -u linear_probe.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset clevr4 --criterion %c --shots %s > %c_fewshot%s_baseline.log 2>&1
findstr /C:"Origin Accuracy:" /C:"Sim Accuracy:" *fewshot*_baseline.log
```

每种设置使用 20 个随机种子，按类别抽取相应数量的训练样本，比较原始 CLIP 和 CRL 特征的逻辑回归分类准确率。重复运行可能覆盖同名日志。

## 6. 官方源码兼容性修复

原始 `linear_probe.py` 中有一个未定义且未使用的函数导入，本分支仅注释该语句：

```python
# from sim_embedding import replace_with_iterative_removal
```

此修复没有改变原始 CRL 的特征计算、分类器或实验评价流程。

## 7. 本地复现结果

以下为本次实际运行的 20 次实验平均指标，单位为百分数（特征维度除外）。

| 条件 | 方法 | 维度 | NMI | 聚类 ACC | ARI | 1-shot | 5-shot | 10-shot |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Color | CLIP | 512 | 0.69 | 12.14 | 0.21 | 26.85 | 57.33 | 69.99 |
| Color | CLIP+CRL | 108 | 88.18 | 87.41 | 81.27 | 65.71 | 89.13 | 93.21 |
| Shape | CLIP | 512 | 74.59 | 74.35 | 65.18 | 58.17 | 83.17 | 89.48 |
| Shape | CLIP+CRL | 318 | 78.58 | 82.43 | 71.96 | 58.73 | 86.61 | 92.29 |
| Texture | CLIP | 512 | 1.14 | 13.15 | 0.43 | 17.45 | 29.40 | 36.31 |
| Texture | CLIP+CRL | 80 | 10.62 | 25.14 | 6.29 | 18.75 | 35.54 | 45.53 |
| Count | CLIP | 512 | 9.42 | 18.90 | 5.68 | 17.50 | 23.43 | 25.45 |
| Count | CLIP+CRL | 60 | 25.75 | 26.42 | 12.66 | 23.38 | 29.58 | 32.42 |

正式日志归档于 `experiment_results/baseline/clustering/` 和 `experiment_results/baseline/fewshot/`，结果汇总文件为 `experiment_results/baseline/baseline_summary.csv`（需确认已创建）。

## 8. 缓存特征与组内协作

每个条件对应三份缓存文件：`<criterion>_image_embedding.npy`、`<criterion>_common_texts.npy`、`<criterion>_labels.txt`。四个条件共 12 份文件，建议通过组内网盘共享，并放入实验模块的 `data/clevr4/` 下。

取得缓存后可以跳过图像和文本特征提取，直接运行聚类与分类实验。当前 `linear_probe.py` 仍会加载 CLIP 模型，因此运行原脚本进行分类时仍需安装 CLIP 并具备相应模型权重；独立实现的缓存评价程序可不加载模型。数据集、模型权重及大型特征缓存不直接提交 GitHub。

后续改进实验应保留原始基线数据，使用相同的评价流程与随机种子，并另行保存改进实验结果。

## Cards 数据集补充复现

### 1. 数据集信息

- 数据集：Cards
- 图片数量：8029
- Number：13个类别
- Suits：4个类别
- 模型：CLIP ViT-B/32
- 实验随机种子：0～19

### 2. 数据集目录结构

```text
CRL_Datasets/
└── cards/
    ├── instance/
    ├── number/
    └── suits/
```

本实验仅使用 number 和 suits 目录。

### 3. 图像及文本特征提取

在 Clustering & Few-shot 目录下执行：

```cmd
for %c in (number suits) do python image_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset cards --criterion %c

for %c in (number suits) do python text_embedding.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset cards --criterion %c
```

数据集路径需要根据实际环境调整。

### 4. 聚类实验

```cmd
for %c in (number suits) do python -u sim_embedding.py --gpu 0 --dataset cards --criterion %c > %c_clustering_baseline.log 2>&1
```

### 5. Few-shot 分类实验

```cmd
for %c in (number suits) do for %s in (1 5 10) do python -u linear_probe.py --gpu 0 --data_path "C:\AI_Projects\CRL_Datasets" --dataset cards --criterion %c --shots %s > %c_fewshot%s_baseline.log 2>&1
```

### 6. 聚类实验结果

| Criterion | Method | Dimension | NMI (%) | ACC (%) | ARI (%) |
|---|---|---:|---:|---:|---:|
| Number | CLIP | 512 | 16.34 | 18.65 | 8.31 |
| Number | CLIP+CRL | 27 | 24.76 | 28.45 | 12.19 |
| Suits | CLIP | 512 | 16.44 | 43.63 | 12.87 |
| Suits | CLIP+CRL | 46 | 38.65 | 64.57 | 35.95 |

### 7. Few-shot 分类实验结果

| Criterion | Method | 1-shot (%) | 5-shot (%) | 10-shot (%) |
|---|---|---:|---:|---:|
| Number | CLIP | 20.63 | 33.75 | 41.85 |
| Number | CLIP+CRL | 17.67 | 44.52 | 51.10 |
| Suits | CLIP | 37.64 | 56.35 | 65.99 |
| Suits | CLIP+CRL | 37.12 | 67.18 | 72.65 |

### 8. 复现结论

已完成 Clevr4-10k 和 Cards 两个数据集、六个条件下
CLIP 与 CLIP+CRL 的聚类及 Few-shot 分类实验。

Cards 分类结果与原论文高度一致。
Suits 条件下的 CRL 聚类结果存在一定数值偏差，
具体原因尚未确定。

全部实验结果保存在 experiment_results/baseline/ 目录中，
包括24份原始日志和72项实验指标。

其他视觉语言模型及图像检索实验暂未复现。
