# 机器学习实践课程大作业：ECG5000 多类机器学习分类与 BBC TextCNN 文本分类

本仓库是机器学习实践课程大作业的完整、可复现交付，同时完成 **基础题（80 分）** 与 **附加题（20 分，选做）**。全部实验数字均由本仓库脚本在本机实际运行产生。

- **学生**：程宇翔　**学号**：2024040323　**班级**：智能2402
- **课程**：机器学习实践
- **完成日期**：2026-12
- **公开仓库**：<https://github.com/cyxwsc/ECG5000-BBC-Classification>
- **完整报告**：[Word](report/01-机器学习实践课程大作业报告-智能2402-2024040323-程宇翔.docx) · [PDF](report/02-机器学习实践课程大作业报告-智能2402-2024040323-程宇翔.pdf)（33 页；摘要中已附本仓库下载链接）

## 1. 结果摘要

### 基础题：ECG5000 五类心搏分类

数据集为 UCR ECG5000，官方划分 500 条训练、4,500 条测试，长度 140，五类 N / R-on-T PVC / PVC / SP/EB / UB。训练集 UB 仅有 2 条，类别严重不平衡。本文使用同一套 5 折分层交叉验证的合并 OOF 预测比较四种监督模型，并以 **OOF 宏平均 F1** 选择最优基线。

| 模型 | 输入维数 | OOF 宏 F1 | 测试准确率 | 测试宏 F1 | 测试宏 AUC |
|---|---:|---:|---:|---:|---:|
| 逻辑回归 | 140 | 0.5750 | 0.9016 | 0.5756 | 0.8683 |
| RBF-SVM（基线） | 140 | **0.6357** | 0.9142 | 0.5727 | 0.8797 |
| 随机森林（500 树） | 140 | 0.5944 | 0.9367 | 0.5387 | 0.9346 |
| KNN（k=5，距离加权） | 140 | 0.6186 | 0.9380 | 0.5653 | 0.8131 |
| **RBF-SVM + PCA-20 + 调参** | **20** | **0.6577** | **0.9398** | **0.5987** | **0.8803** |

优化在训练集内部联合搜索 **480 组**配置（PCA 维数 × C × γ × class_weight），最终选中 `StandardScaler → PCA(20) → SVC(RBF, C=10, gamma=0.005, class_weight=None)`。相对基线 SVM：测试准确率 **+2.56 个百分点**、宏 F1 **+0.0260**，有效特征从 140 降到 20（-85.7%）。宏召回率（平衡准确率）从 0.5552 微降到 0.5531，报告对此做了如实讨论。

无监督对照 KMeans（k=5，仅在训练集拟合，匈牙利映射仅在训练集确定）测试集：ARI **0.4891**、NMI **0.5309**、映射后准确率 **0.6242**、宏 F1 **0.3801**、轮廓系数（2,000 抽样）**0.2320**。它捕获了粗粒度形态结构，但明显弱于监督模型。

### 附加题：BBC News 五类主题 TextCNN 分类

BBC News 原始全文共 2,225 篇；审计发现 **98 对完全重复文章**，因此按正文 SHA-256 哈希分组、按类别分层的 70%/15%/15% 划分为 **1,558 / 333 / 334**，确保重复文章不跨子集。分词器和词表只在训练集拟合：16,358 个词元（`<pad>=0, <unk>=1`，min_freq=2），训练集词元覆盖率 98.51%，`max_len=512`。

自实现 TextCNN（词嵌入 → 多宽度一维卷积 → 带填充屏蔽的全局最大池化 → dropout → 全连接）以 128 维嵌入、3/4/5 卷积核、每核 100 个滤波器、dropout 0.5、AdamW（lr=1e-3, weight_decay=1e-4）、最大 50 epoch 和验证集宏 F1 早停为基线。随后在验证集上对 **12 组候选 × 3 个种子（42/43/44）** 做软投票搜索，测试集不参与候选排序。选中 **C10**：256 维嵌入、每核 64 个滤波器、卷积核 2/3/4/5、dropout 0.5、lr=5e-4、weight_decay=1e-3、label_smoothing=0.05。最后用 **5 个种子（42–46）** 重训基线与优化配置。

| 模型 | 验证宏 F1（5 种子集成） | 测试准确率 | 测试宏 F1 | 测试加权 F1 | 测试宏 AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF（词 1–2 gram）+ 逻辑回归（参照） | — | 0.9701 | 0.9691 | 0.9700 | 0.9977 |
| TextCNN 默认基线（5 种子集成） | 0.9617 | 0.9671 | 0.9669 | 0.9672 | 0.9983 |
| **TextCNN 优化 C10（5 种子集成）** | **0.9702** | **0.9731** | **0.9727** | **0.9731** | **0.9989** |

优化相对默认基线的 5 种子集成：测试准确率 **+0.60 个百分点**、宏 F1 **+0.0059**。单模型（5 个种子）测试宏 F1：基线 0.9614±0.0039，优化 0.9709±0.0035。优化配置使用标签平滑，因此其 log-loss（0.1861）高于基线的普通交叉熵 log-loss（0.0957），两种损失目标不可直接比较；报告已明确说明这一点。优化集成共有 9/334 篇测试文章误分类，主要是 business↔tech、politics↔tech 等边界样本。

## 2. 目录结构

```text
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                         数据来源、许可与校验说明
│   ├── raw/ecg5000/                      ECG5000_TRAIN/TEST.arff 及派生文本
│   ├── raw/bbc/                          bbc-fulltext.zip、bbc-bow.zip
│   ├── processed/ecg5000/ecg5000.npz
│   ├── processed/bbc/                    splits.csv, train/val/test.csv
│   └── processed/data_audit.json          SHA-256、分布、重复文本与切分审计
├── scripts/
│   ├── 00_prepare_data.py                数据准备、分组划分与审计
│   ├── 01_base_ecg5000.py                基础题全流程
│   ├── 02_bonus_bbc_textcnn.py           附加题搜索、最终重训与集成
│   ├── 03_bbc_overview_figure.py         BBC 数据探索图
│   ├── 04_generate_report.py             读取真实结果生成 Word 报告
│   ├── export_report_pdf.ps1             Word COM 更新目录并导出 PDF（Windows）
│   ├── common.py                        路径、随机种子、绘图与序列化
│   ├── textcnn_utils.py                 词表、TextCNN、训练与预测
│   └── report_helpers.py                 Word 排版辅助
├── results/
│   ├── base_ecg/                         监督/无监督指标、OOF、预测、搜索、模型、图
│   └── bonus_bbc/                        搜索过程、种子指标、历史、混淆矩阵、模型、图
├── report/                               Word 与 PDF 最终报告
└── tests/test_project.py                 pytest 交付物与数值一致性检查
```

说明：`data/raw/bbc/bbc/` 的 2,225 个小文本文件可从同目录的 `bbc-fulltext.zip` 完全重建，因此未纳入 Git 跟踪；原始 zip 已包含全部全文。其余原始和处理数据均已提交。

## 3. 环境与复现

实际运行环境：Windows 11、Intel Core i7-13650HX（14 核 20 线程）、16 GB RAM、NVIDIA GeForce RTX 4060 Laptop GPU 8 GB、Python 3.13.12、numpy 2.4.3、pandas 2.3.3、scipy 1.16.3、scikit-learn 1.8.0、torch 2.11.0+cu126、matplotlib 3.10.8、seaborn 0.13.2。精确依赖见 [requirements.txt](requirements.txt)。

在仓库根目录：

```bash
python -m pip install -r requirements.txt

python scripts/00_prepare_data.py        # 生成 npz、CSV、数据审计；清理/重建 BBC 解压目录
python scripts/01_base_ecg5000.py        # 基础题：约 1–2 分钟
python scripts/02_bonus_bbc_textcnn.py   # 附加题：12×3 搜索 + 2×5 最终模型，RTX 4060 约 13 分钟
python scripts/03_bbc_overview_figure.py
python scripts/04_generate_report.py

# Windows + Microsoft Word：刷新目录/PAGE/NUMPAGES 域并导出 PDF
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/export_report_pdf.ps1

python -m pytest tests -q
```

如果使用不同的 CUDA/驱动环境，请先按 PyTorch 官方说明安装匹配的 GPU 版本。TextCNN 固定了 Python/NumPy/PyTorch 与 DataLoader 的随机种子，并开启 cuDNN deterministic；浮点 GPU 归约仍可能带来极小的逐位差异。

## 4. 实验协议与防泄漏要点

- ECG5000 使用官方 500/4,500 划分；StandardScaler、PCA 和 KMeans 只在训练集拟合，PCA 在每折管道内部拟合。基线比较使用同一 5 折分层划分的**合并 OOF** 预测，而不是各折宏 F1 再平均。
- 训练集中 UB 仅 2 条，某些验证折不含 UB；所有 OOF/测试指标固定 `labels=[1,2,3,4,5]` 计算，避免缺失类别带来的宏平均偏差。学习曲线每折最多 400 条训练样本，因此横轴止于 400。
- 基础题以 OOF 宏 F1 作为模型/超参数选择主指标；4 个基线、480 组 PCA+SVM 搜索均在训练集 OOF 上完成，官方测试集只用于最终比较。
- BBC 划分按正文 SHA-256 分组，98 对重复文章不跨 train/val/test；词表只由训练集构建。12 组候选仅按验证集 3 种子软投票宏 F1（同分时看验证 log-loss）选择；测试集只在配置确定后的最终 5 种子评估中读取。

## 5. 文件与对应结果

- 基础题指标：`results/base_ecg/metrics_{oof,test}_all.csv`、`baseline_vs_optimized.csv`、`classification_report_*.csv`、`confusion_matrix_*.csv`。
- 基础题搜索：`results/base_ecg/tuning_svm_pca_results.csv`（480 行完整记录）；最终权重 `best_svm_pca_model.joblib`、`kmeans_model.joblib`。
- 基础题图：`results/base_ecg/figures/`（数据分布、波形、学习曲线、模型对比、KMeans PCA、PCA 调参、混淆矩阵）。
- 附加题搜索：`results/bonus_bbc/search_results.csv`、`selection.json`、`summary.json`；单种子指标 `per_seed_metrics.csv`；历史 `history_*_all_seeds.csv` 与 `history_*_mean_std.csv`。
- 附加题模型：`textcnn_baseline_seed42.pt`、`textcnn_optimized_seed42.pt`；完整 5 种子集成由脚本按 42–46 重训得到，全部超参数、词表与种子写入 `summary.json`/`evaluation_*.json`。
- 报告图件：`results/bonus_bbc/figures/`；最终 Word/PDF 在 `report/`。

## 6. 数据来源与许可（摘要）

- **ECG5000**：UCR Time Series Archive 的公开基准；本次从公开教学镜像的 `ECG5000_TRAIN.arff` / `ECG5000_TEST.arff` 获取，数据规模、类别与官方划分一致。校验和与来源细节见 [data/README.md](data/README.md)。引用 Dau et al. (2019)。
- **BBC News**：UCD Machine Learning Group 提供；原始文章版权归 BBC，仅限非商业研究使用。引用 Greene & Cunningham (2006)。详见 [data/README.md](data/README.md) 与归档内 `README.TXT`。

本仓库不包含任何账号密码、PAT 或其他凭据；请勿在公开 issue/PR 中粘贴敏感信息。
