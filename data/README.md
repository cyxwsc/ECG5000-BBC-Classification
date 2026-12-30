# 数据来源与许可

本目录保存两个公开课程实验数据集。所有实验均使用本目录中的原始文件或由其确定性生成的派生文件。

## ECG5000（基础题）

- 数据集：ECG5000，5 类、140 个时间点、5,000 条心搏片段；官方训练/测试规模为 500/4,500。
- 官方归档：UCR Time Series Classification Archive，<https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>。
- 本次获取：由于 UCR 2018 全归档约 316 MB、从本机到原站速度很慢，实际从公开教学镜像
  <https://github.com/illinois-ipaml/MachineLearningForPhysics/tree/main/data> 下载
  `ECG5000_TRAIN.arff` 与 `ECG5000_TEST.arff`。二者的维度、标签集合、类别计数与 UCR 官方划分一致，
  原始 ARFF 与 SHA-256 均保存在 `data/raw/ecg5000/` 与 `data/processed/data_audit.json`。
- `data/raw/ecg5000/ECG5000_*.txt` 是脚本把原始 ARFF 转换为“标签在首列”的 UCR 文本格式的确定性派生文件，便于检查。
- `data/processed/ecg5000/ecg5000.npz` 含 `X_train, y_train, X_test, y_test`，是训练/评估脚本实际读取的数组。
- 引用：Dau et al., *The UCR Time Series Archive*, IEEE/CAA Journal of Automatica Sinica, 2019。
  常见说明把该数据集追溯至 PhysioNet 的 BIDMC 充血性心力衰竭数据库（Goldberger et al., 2000）。
- 使用范围：公开基准数据，用于课程教学与研究；本仓库不对原始数据主张版权。

## BBC News（附加题）

- 数据集：BBC News 全文，2,225 篇、五个主题（business, entertainment, politics, sport, tech），2004–2005 年。
- 来源：UCD Machine Learning Group，<http://mlg.ucd.ie/datasets/bbc.html>。
- 原始文件：`data/raw/bbc/bbc-fulltext.zip`（原始全文，2.8 MB）与 `data/raw/bbc/bbc-bow.zip`（官方预处理的词袋矩阵，仅作来源留存）。
- `data/raw/bbc/bbc/` 是原始归档解压出的逐篇文本，由 `scripts/00_prepare_data.py` 从 zip 确定性重建；为保持 Git 仓库轻量，`.gitignore` 默认不提交这一目录，但 `data/raw/bbc/bbc-fulltext.zip` 已包含全部原文。
- `data/processed/bbc/` 保存 PCA/分层分组划分后的 `train.csv`、`val.csv`、`test.csv` 与 `splits.csv`。划分按正文 SHA-256 哈希分组，避免 98 对完全重复文章跨子集泄漏。
- 许可与版权：UCD 页面和归档内 `README.TXT` 明确说明该数据仅可用于非商业研究，原始文章版权归 BBC 所有。本仓库将其用于课程教学与研究，不用于商业目的；如需再分发或使用，请遵循 UCD 页面及 BBC 的版权要求。
- 引用：Greene & Cunningham, *Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering*, ICML 2006。

## 校验

所有原始、派生及处理文件的 SHA-256、维度、类别计数、重复文本统计与切分统计均记录在
`data/processed/data_audit.json` 中；重新生成命令为：

```bash
python scripts/00_prepare_data.py
```
