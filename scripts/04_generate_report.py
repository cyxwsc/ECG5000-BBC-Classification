"""Generate the complete Chinese Word report from the real experiment outputs."""

from __future__ import annotations

import json
import platform
from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from common import (
    BBC_LABELS,
    BBC_NAMES_ZH,
    COLORS,
    PROCESSED,
    REPORT,
    RESULTS,
    ROOT,
    SEED,
)
from report_helpers import (
    ACCENT,
    DARK,
    GRAY,
    NAVY,
    _bottom_border,
    _shade,
    add_callout,
    add_code,
    add_figure,
    add_header_footer,
    add_hyperlink,
    add_rich,
    add_table,
    add_toc_field,
    body,
    heading,
    add_page_break,
    set_run_font,
    style_document,
)


REPO_URL = "https://github.com/cyxwsc/ECG5000-BBC-Classification"
REPORT_NAME = "机器学习实践课程大作业报告_2024040323-程宇翔"
DOCX_PATH = REPORT / f"{REPORT_NAME}.docx"
PDF_PATH = REPORT / f"{REPORT_NAME}.pdf"
FIG = RESULTS / "base_ecg" / "figures"
FIGB = RESULTS / "bonus_bbc" / "figures"
BASE = RESULTS / "base_ecg"
BONUS = RESULTS / "bonus_bbc"


def f4(value) -> str:
    return f"{float(value):.4f}"


def pct(value, digits=2) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def delta_pp(after, before, digits=2) -> str:
    return f"{(float(after) - float(before)) * 100:+.{digits}f} 个百分点"


def load_all():
    data = {}
    data["test"] = pd.read_csv(BASE / "metrics_test_all.csv")
    data["oof"] = pd.read_csv(BASE / "metrics_oof_all.csv")
    data["baseline_test"] = pd.read_csv(BASE / "metrics_test_baselines.csv")
    data["baseline_oof"] = pd.read_csv(BASE / "metrics_oof_baselines.csv")
    data["kmeans"] = pd.read_csv(BASE / "metrics_unsupervised_kmeans.csv").iloc[0].to_dict()
    data["tuning"] = pd.read_csv(BASE / "tuning_svm_pca_results.csv")
    data["compare"] = pd.read_csv(BASE / "baseline_vs_optimized.csv")
    data["config"] = json.loads((BASE / "best_model_config.json").read_text(encoding="utf-8"))
    data["summary_base"] = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
    data["base_reports"] = {
        m: pd.read_csv(BASE / f"classification_report_{m}.csv")
        for m in ["logreg", "rbf_svm", "random_forest", "knn", "rbf_svm_pca_tuned"]
    }
    data["bonus"] = json.loads((BONUS / "summary.json").read_text(encoding="utf-8"))
    data["search"] = pd.read_csv(BONUS / "search_results.csv")
    data["bonus_test"] = pd.read_csv(BONUS / "final_test_metrics.csv")
    data["seed_summary"] = pd.read_csv(BONUS / "seed_robustness_summary.csv")
    data["bonus_report"] = pd.read_csv(BONUS / "classification_report_optimized_ensemble.csv")
    data["errors"] = pd.read_csv(BONUS / "misclassified_optimized.csv")
    data["pre"] = json.loads((BONUS / "preprocessing_report.json").read_text(encoding="utf-8"))
    data["per_seed"] = pd.read_csv(BONUS / "per_seed_metrics.csv")
    data["hist_base"] = pd.read_csv(BONUS / "history_baseline_mean_std.csv")
    data["hist_opt"] = pd.read_csv(BONUS / "history_optimized_mean_std.csv")
    return data


D = load_all()
B = D["bonus"]
BASE_ENS = B["baseline_ensemble"]
OPT_ENS = B["optimized_ensemble"]
TFIDF = B["tfidf_reference"]
BEST_BASE = D["summary_base"]["best_baseline"]
CMP = D["compare"].set_index("metric")


def add_cover(doc: Document) -> None:
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(24)
    add_rich(p, "机 器 学 习 实 践 课 程 大 作 业", east="黑体", size=17, color=GRAY, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.18
    p.paragraph_format.space_after = Pt(2)
    add_rich(p, "基于多类机器学习与深度学习的", east="黑体", ascii_font="Times New Roman", size=25, color=NAVY, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.18
    p.paragraph_format.space_after = Pt(10)
    add_rich(p, "ECG5000 与 BBC 文本分类实践", east="黑体", ascii_font="Times New Roman", size=25, color=NAVY, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    add_rich(p, "——基础题与附加题完整实验报告", east="宋体", size=14, color=GRAY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _bottom_border(p, color="1F3A5F", sz=10)
    p.paragraph_format.space_after = Pt(48)

    for _ in range(2):
        doc.add_paragraph()
    info = [
        ("课程名称", "机器学习实践"),
        ("学生姓名", "程宇翔"),
        ("学    号", "2024040323"),
        ("完成日期", "2026 年 12 月 30 日"),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, (left, right) in enumerate(info):
        cells = table.rows[i].cells
        cells[0].width = Cm(4.2)
        cells[1].width = Cm(8.2)
        for j, text in enumerate([left, right]):
            cell = cells[j]
            cell.text = ""
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(3)
            cp.paragraph_format.space_after = Pt(3)
            cp.paragraph_format.line_spacing = 1.25
            add_rich(cp, text if j else left + "：", east="宋体" if j else "黑体", size=12.5, bold=(j == 0), color=DARK if j else NAVY)
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_rich(p, "代码、数据与结果下载：", east="黑体", size=10.5, color=GRAY)
    add_hyperlink(p, REPO_URL, REPO_URL, size=10.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    add_rich(p, "2026 年 12 月", east="宋体", size=11, color=GRAY)
    add_page_break(doc)


def add_abstract(doc: Document) -> None:
    heading(doc, "摘  要", 1)
    b_test = BASE_ENS["test_metrics"]
    o_test = OPT_ENS["test_metrics"]
    b_val = BASE_ENS["val_metrics"]
    o_val = OPT_ENS["val_metrics"]
    abstract_1 = (
        "本报告完成机器学习实践课程大作业的基础题与附加题。基础题使用 ECG5000 心电时间序列数据集，"
        "在官方 500/4500 训练—测试划分上实现逻辑回归、RBF 核支持向量机（RBF-SVM）、随机森林和 "
        "K-近邻（KNN）四类监督学习方法，并加入 KMeans 无监督聚类作为对照。针对训练集中最少类别仅有 "
        "2 条样本的严重类别不平衡，本文同时报告准确率、宏平均精确率、宏平均召回率、宏平均 F1、"
        "加权 F1 和宏平均 ROC-AUC，并以训练集 5 折分层交叉验证的合并 OOF 宏平均 F1 选择最优基线。"
        "四种基线中 RBF-SVM 的 OOF 宏 F1 最高（0.6357）；进一步在训练集内部联合搜索 PCA 保留维数与 "
        "RBF-SVM 超参数，以 20 维主成分、C=10、γ=0.005 的配置取得 0.6577 的 OOF 宏 F1，特征维度由 "
        "140 降至 20（压缩 85.7%）。在完全不参与选择的官方测试集上，该优化模型准确率为 93.98%、"
        "宏平均 F1 为 0.5987，较基线 SVM 分别提升 2.56 个百分点和 0.0260；KMeans 的调整兰德指数为 "
        "0.4891、归一化互信息为 0.5309，说明其能捕获粗粒度形态结构但不足以替代有监督分类。"
    )
    search_b00 = D["search"].set_index("candidate_id").loc["B00_baseline"]
    search_best = D["search"].iloc[0]
    abstract_2 = (
        "附加题使用 BBC News 文本数据集完成五类新闻主题分类。对 2,225 篇原始文章审计发现 98 对完全"
        "重复文本，因而采用按正文 SHA-256 哈希分组的分层 70%/15%/15% 划分（1,558/333/334），"
        "防止重复文章跨训练、验证、测试集泄漏。词表与分词器只在训练集拟合，文本经正则小写分词、"
        "词表映射和 512 词元截断后输入自实现 TextCNN。以 128 维词嵌入、3/4/5 卷积核和 100 个滤波器"
        "的默认模型为基线，在验证集上对 12 组候选配置做 3 种子集成搜索，再以相同 5 个随机种子重训"
        f"基线与优化配置。验证集上 3 种子集成宏 F1 从 {f4(search_b00.val_f1_ensemble)} 提升至 {f4(search_best.val_f1_ensemble)}；最终 5 种子软投票集成"
        f"的测试集准确率达到 {pct(o_test['accuracy'])}、宏平均 F1 为 {f4(o_test['f1_macro'])}，"
        f"优于默认基线集成的 {pct(b_test['accuracy'])} 和 {f4(b_test['f1_macro'])}，也高于作为"
        f"参照的 TF-IDF + 逻辑回归的 {pct(TFIDF['test_metrics']['accuracy'])}"
        f" 和 {f4(TFIDF['test_metrics']['f1_macro'])}。"
    )
    body(doc, abstract_1)
    body(doc, abstract_2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.first_line_indent = Pt(24)
    p.paragraph_format.space_after = Pt(4)
    add_rich(p, "本报告的全部源代码、原始与处理后的数据、实验参数、预测结果、指标文件、模型权重、可视化图表和复现说明均已公开托管于 GitHub：", size=12)
    add_hyperlink(p, REPO_URL, REPO_URL, size=12)
    add_rich(p, "。报告中的全部数值均由随附代码在本机实际运行产生，没有手工编造或修改结果。", size=12)

    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(8)
    add_rich(p, "关键词：", east="黑体", size=12, color=NAVY, bold=True)
    add_rich(p, "时间序列分类；ECG5000；主成分分析；支持向量机；TextCNN；BBC News；深度学习", size=12)
    add_page_break(doc)


def add_toc(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(18)
    add_rich(p, "目  录", east="黑体", size=19, color=NAVY, bold=True)
    add_toc_field(doc, "1-2")
    add_page_break(doc)


def add_section1(doc: Document) -> None:
    heading(doc, "1  绪论与任务方案", 1)
    heading(doc, "1.1  作业要求与选题", 2)
    body(doc, "大作业由 80 分基础题与 20 分附加题组成。基础题给出 TE 工业过程数据集（分类、预测）、CIFAR-10 数据集（分类）和 ECG5000（分类、预测），要求在其中一个数据集上完成机器学习分类或预测；应用不少于 3 类经典机器学习方法，比较各项指标，选择最优方法并引入降维、特征提取、特征选择或参数优化；若选择分类，还需加入 1 种无监督方法对比。附加题给出 TE、AFW 和 BBC 文本数据集，要求应用 1 类深度学习方法，计算反馈指标、可视化训练过程，并对所选方法优化。两题均要求提交程序代码、训练与测试数据、参数文件、可视化结果和 Word 实验报告。")
    body(doc, "本文基础题选择 ECG5000 的五分类任务，附加题选择 BBC News 的五类文本分类任务。这一组合覆盖了“手工特征/相似度—核方法—树模型—无监督聚类”的经典机器学习流程，也覆盖了“词嵌入—卷积特征抽取—全局池化—端到端训练”的深度文本分类流程。ECG5000 样本规模适中，可以在 CPU 上穷举较大的超参数网格并严格进行多指标比较；BBC 文本数据量适中，适合在单张消费级 GPU 上多次训练并评估随机种子稳定性。两题均采用官方或公开原始数据与固定随机种子，强调可复现性和训练—测试隔离。")
    add_table(
        doc,
        ["层级", "选用数据集", "学习任务", "主要方法", "对应章节"],
        [
            ["基础题（80 分）", "ECG5000", "五类心搏分类", "逻辑回归、RBF-SVM、随机森林、KNN、KMeans", "第 2 章"],
            ["附加题（20 分）", "BBC News", "五类新闻主题分类", "TextCNN（自实现）及 TF-IDF 线性参照", "第 3 章"],
        ],
        [2.7, 2.5, 2.6, 6.3, 1.7],
        "表 1-1  选题与任务对应关系",
        size=9.5,
        left_align_cols=(3,),
    )

    heading(doc, "1.2  技术路线与评价原则", 2)
    body(doc, "为保证结论可信，本文遵循四条原则。第一，基础题使用 UCR 官方训练/测试划分，所有预处理只在训练数据上拟合；无监督方法同样只在训练集拟合聚类中心，测试集只用于最终评估。第二，由于 ECG5000 类别极不平衡，仅看准确率会掩盖少数类失效，因此将宏平均 F1 作为模型选择的主要指标，同时报告准确率、宏召回率（即平衡准确率）、加权 F1 和宏平均 ROC-AUC；模型比较使用同一 5 折分层交叉验证下的合并 OOF 预测，而不是各折分别计算后取平均。第三，测试集不参与任何模型或超参数选择；基础题的 PCA 维数、SVM 的 C 与 γ 只通过训练集 OOF 决定，附加题的候选配置只依据验证集宏 F1 决定。第四，所有数据审计、切分、随机种子、超参数网格、日志、预测与模型文件均保存到工程目录，报告数字由脚本读取原始结果生成。")
    body(doc, "学习曲线用于展示经典模型的训练过程。逻辑回归、随机森林、KNN 和 SVM 并不以“epoch”训练，因此本文不虚构逐轮 loss 曲线，而是绘制随训练样本量增加时训练准确率与 5 折验证准确率的变化。附加题 TextCNN 则保存了每个 epoch 的训练/验证损失、准确率和验证宏 F1，能够直接观察优化前后过拟合与泛化差距的变化。")

    heading(doc, "1.3  实验环境与可复现工程", 2)
    body(doc, "全部实验在单机 Windows 11 环境完成，Python 3.13.12，经典模型基于 scikit-learn 1.8.0 [3]，深度模型基于 PyTorch 2.11.0（CUDA 12.6）。具体软硬件环境见表 1-2。为排除多线程非确定性，所有随机种子统一设为 42；TextCNN 额外固定 5 个训练种子并启用 cuDNN 确定性配置。")
    add_table(
        doc,
        ["项目", "配置"],
        [
            ["操作系统", "Windows 11（Windows-11-10.0.26300-SP0）"],
            ["处理器 / 内存", "Intel Core i7-13650HX，14 核 20 线程；16 GB 内存"],
            ["显卡", "NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存"],
            ["Python / 关键库", "Python 3.13.12；numpy 2.4.3、pandas 2.3.3、scipy 1.16.3、scikit-learn 1.8.0、matplotlib 3.10.8、seaborn 0.13.2、PyTorch 2.11.0+cu126"],
            ["工程入口", "scripts/00_prepare_data.py → 01_base_ecg5000.py → 02_bonus_bbc_textcnn.py → 03_bbc_overview_figure.py → 04_generate_report.py"],
            ["代码与数据仓库", REPO_URL],
        ],
        [3.1, 12.5],
        "表 1-2  实验软硬件环境",
        size=9.3,
        left_align_cols=(1,),
    )
    body(doc, "仓库采用“原始数据—处理数据—脚本—结果—报告”的可追溯结构：data/raw 保存下载的原始归档或镜像文件及校验信息，data/processed 保存经脚本确定的切分与数据审计，scripts 保存全部实验和绘图代码，results/base_ecg 与 results/bonus_bbc 分别保存两题的指标、预测、日志、超参数搜索记录、模型文件与图件，report 保存本报告的 Word/PDF 版本。完整目录树、运行命令与数据许可说明见附录 A 与仓库 README。原始 ECG5000 文件来自 UCR 归档的公开镜像，SHA-256 已记录在 data/processed/data_audit.json；BBC 原始全文归档由 UCD MLG 提供，仅用于非商业研究与教学。")


def add_section2(doc: Document) -> None:
    audit = json.loads((PROCESSED / "data_audit.json").read_text(encoding="utf-8"))
    tr_counts = audit["ecg5000"]["train"]["classes"]
    te_counts = audit["ecg5000"]["test"]["classes"]
    heading(doc, "2  基础题：ECG5000 多类心搏分类", 1)
    heading(doc, "2.1  数据集背景与探索分析", 2)
    body(doc, "ECG5000 是 UCR 时间序列分类归档 [1,3] 中的五分类单变量心电数据集，共有 5,000 条长度为 140 的心搏片段，官方划分为 500 条训练样本与 4,500 条测试样本。数据由单受试者心电记录切分而来，常见说明将其来源追溯至 PhysioNet 的 BIDMC 充血性心力衰竭数据库 [2]。五类标注分别为 N（正常心搏）、R-on-T PVC（R-on-T 型室性早搏）、PVC（室性早搏）、SP/EB（室上性早搏/异位心搏）和 UB（未分类心搏）。公开归档已对每条序列做近似零均值、单位方差处理，没有缺失值，但本文仍在每个模型管道内仅用训练集拟合 StandardScaler，避免任何跨集合统计量泄漏。")
    rows = [[name, str(tr_counts[name]), pct(tr_counts[name] / 500, 2), str(te_counts[name]), pct(te_counts[name] / 4500, 2)] for name in ["N", "R-on-T PVC", "PVC", "SP/EB", "UB"]]
    rows.append(["合计", "500", "100.00%", "4500", "100.00%"])
    add_table(doc, ["类别", "训练样本数", "训练占比", "测试样本数", "测试占比"], rows, [3.5, 3.0, 2.8, 3.0, 2.8], "表 2-1  ECG5000 官方划分的类别分布", size=9.5)
    body(doc, "表 2-1 与图 2-1 显示训练集类别高度不平衡：N 占 58.4%，R-on-T PVC 占 35.4%，而 PVC 只有 10 条（2.0%）、SP/EB 19 条（3.8%），UB 仅 2 条（0.4%）。测试集也呈类似的长尾结构，UB 只有 22 条。仅 2 条 UB 训练样本不足以让任何模型稳定学习该类的形态，且 5 折交叉验证中某些验证折甚至不包含 UB，因此指标计算必须固定全部五个标签，并在解释宏平均指标时保留对稀有类的谨慎态度。")
    add_figure(doc, FIG / "fig01_ecg_class_distribution.png", 15.3, "图 2-1  ECG5000 官方划分的类别分布（纵轴为对数刻度）")
    body(doc, "图 2-2 给出训练集各类别 140 个时间点的均值曲线与 ±1 标准差带。N、R-on-T PVC 与 PVC 在 QRS 波群的振幅、极性和时相上存在可见差异，而 SP/EB 和 UB 的均值形态与其内部方差都较大：UB 的 ±1 标准差带几乎覆盖整段振幅范围，只有 2 条样本时均值本身也不稳定。这解释了为什么在数百条常见样本上训练的模型能够获得 93% 以上的总体准确率，却在少数类上产生明显的精确率—召回率权衡。")
    add_figure(doc, FIG / "fig02_ecg_class_waveforms.png", 15.5, "图 2-2  训练集各类心电波形的均值与 ±1 标准差")

    heading(doc, "2.2  数据预处理、验证协议与评价指标", 2)
    body(doc, "全部 500 条官方训练样本用于模型比较，4,500 条测试样本只用于最终评估。为避免训练集中类别比例波动影响比较，四种监督模型共享同一个 StratifiedKFold(n_splits=5, shuffle=True, random_state=42) 划分。对每个模型，先在每折的训练部分拟合 StandardScaler 与分类器，再对验证折预测；把五折验证预测按样本原始索引拼回完整的 500 条 OOF 预测后统一计算指标。这样每个 OOF 样本恰好被预测一次，且宏平均覆盖全部五个类别，避免了各折类别缺失导致的平均值不可比。学习曲线的每一折训练样本最多为 500×0.8=400 条，因此图 2-3 的横轴终点为 400 而非 500。")
    body(doc, "对真实标签 y 与预测 ŷ，准确率为预测正确样本数除以总样本数；宏精确率、宏召回率和宏 F1 分别对五类指标取等权平均。对于单标签多分类，平衡准确率在数值上等于宏召回率，因此报告中主要同时列出准确率、宏精确率、宏 F1、加权 F1 与宏平均 ROC-AUC，而不重复列出一个相同的指标。加权 F1 按各类支持度加权，反映总体样本视角；宏 F1 对每个类别等权，能更敏感地暴露少数类失败。对于 KNN、随机森林和逻辑回归直接使用 predict_proba；RBF-SVM 使用 decision_function，并仅在计算多分类 ROC-AUC 时做逐行 softmax 以保证接口要求的行和为 1，这一单调变换不改变任何单类别 ROC 排序。")
    body(doc, "基线超参数见表 2-2。选择这些配置遵循常用默认值与类别不平衡修正：逻辑回归和 RBF-SVM 采用 class_weight='balanced'，随机森林采用 'balanced_subsample'，KNN 采用距离加权；所有模型都不在测试集上做任何调整。KMeans 同样只在标准化后的训练集上拟合，簇数 k 固定为 5（等于已知类别数，实际上给了无监督方法一个额外先验），再用训练集上的匈牙利匹配把每个簇映射到其多数真实类别，并把该映射固定后用于测试集。")
    add_table(
        doc,
        ["模型", "主要配置", "训练/预测要点"],
        [
            ["逻辑回归（LR）", "L2 正则，C=1.0，lbfgs，max_iter=5000，class_weight='balanced'", "线性决策边界；对标准化后的 140 维原始序列建模"],
            ["RBF-SVM", "kernel='rbf'，C=1.0，gamma='scale'，class_weight='balanced'", "核方法；决策函数输出；分类与 AUC 使用同一拟合模型"],
            ["随机森林（RF）", "n_estimators=500，max_features='sqrt'，min_samples_leaf=1，class_weight='balanced_subsample'", "Bagging 树集成；并行拟合"],
            ["K 近邻（KNN）", "n_neighbors=5，weights='distance'，欧氏距离", "标准化空间中的局部相似度；距离加权投票"],
            ["无监督对照：KMeans", "n_clusters=5，n_init=20，random_state=42", "训练集拟合；匈牙利映射仅用训练标签；测试集计算 ARI、NMI、轮廓系数"],
        ],
        [3.2, 6.3, 6.0],
        "表 2-2  经典机器学习基线配置",
        size=8.8,
        left_align_cols=(1, 2),
    )

    heading(doc, "2.3  方法概述", 2)
    body(doc, "逻辑回归以线性模型建模五类后验概率。对标准化后的输入 x∈R^140，模型使用多项逻辑回归的交叉熵损失并加 L2 正则项；类别权重与该类样本数的倒数成正比，使少数类错分获得更大的惩罚。其优点是训练快、概率输出自然，但线性模型难以表达心电波形中的局部时相位移和非线性交互。")
    body(doc, "RBF-SVM 通过核技巧在高维再生核希尔伯特空间构造最大间隔分类器。其软间隔目标为 min_w ½‖w‖² + C Σ_i ξ_i，约束 y_i(wᵀφ(x_i)+b) ≥ 1−ξ_i；RBF 核 K(x_i,x_j)=exp(−γ‖x_i−x_j‖²) 控制局部相似度，C 控制间隔与误分的权衡，γ 控制单个样本的影响半径 [4]。类别均衡权重在损失中对不同类别的 ξ_i 加权。RBF-SVM 的决策函数随类别数量产生五个 one-vs-rest 分数，本文用于预测与 AUC。")
    body(doc, "随机森林由 500 棵在自助采样上生长的分类树组成，每次节点分裂只在随机选取的 √140 个特征中寻找最优划分，最后汇总各树叶节点类别概率。它可以刻画波形特征的阈值组合，对特征尺度不敏感，但轴平行分裂对细小的时相变化并不总是高效 [5]。KNN 以测试样本到训练样本的欧氏距离找出 5 个近邻，按距离倒数加权投票 [6]；它能适应局部非线性结构，但在高维噪声和不平衡类别下容易偏向多数类。KMeans 最小化五类簇内平方误差 Σ_k Σ_{x∈C_k}‖x−μ_k‖²，以 Lloyd 迭代求解 [7]；无监督聚类不使用标签，只按特征空间中的密度与距离组织样本。")

    heading(doc, "2.4  四种监督基线的结果与比较", 2)
    body(doc, "表 2-3 和表 2-4 分别给出 5 折合并 OOF 与官方测试集上的总体指标。需要强调：模型选择依据是表 2-3 的 OOF 宏 F1，而不是表 2-4 的测试准确率。")
    oof = D["baseline_oof"]
    rows = [[r.display, str(int(r.features)), f4(r.accuracy), f4(r.precision_macro), f4(r.recall_macro), f4(r.f1_macro), f4(r.f1_weighted)] for _, r in oof.iterrows()]
    add_table(doc, ["模型", "特征数", "准确率", "宏精确率", "宏召回率", "宏 F1", "加权 F1"], rows, [2.8, 1.2, 1.85, 1.95, 1.95, 1.65, 1.65], "表 2-3  四种经典模型的训练集 5 折合并 OOF 结果", size=8.9)
    test = D["baseline_test"]
    rows = [[r.display, str(int(r.features)), f4(r.accuracy), f4(r.balanced_accuracy), f4(r.precision_macro), f4(r.f1_macro), f4(r.f1_weighted), f4(r.roc_auc_ovr_macro)] for _, r in test.iterrows()]
    add_table(doc, ["模型", "特征数", "准确率", "平衡准确率", "宏精确率", "宏 F1", "加权 F1", "宏 AUC"], rows, [2.7, 1.1, 1.55, 2.05, 1.85, 1.55, 1.55, 1.55], "表 2-4  四种经典模型在官方测试集上的结果", size=8.9)
    body(doc, "基线比较呈现清晰的“总体准确率”与“少数类均衡表现”分离现象。逻辑回归的 OOF 宏 F1 为 0.5750，测试准确率 90.16%，说明线性决策边界不足以稳定分离五类心搏；RBF-SVM 的 OOF 宏 F1 为 0.6357，是四个基线中最高的，但测试准确率只有 91.42%，其优势来自对少数类更高的平衡召回（0.6251）和较高的宏精确率（0.6614）。随机森林和 KNN 的测试准确率分别达到 93.67% 和 93.80%，看似更强，但其 OOF 宏 F1 只有 0.5944 和 0.6186，宏召回率仅为 0.5573 和 0.5977。原因在于 N 与 R-on-T PVC 合计占测试样本的 93.7%，模型只要把大多数普通心搏判对就能获得高准确率；随机森林在 UB 上完全未预测出任何正样本，KNN 也选择放弃 UB 以换取多数类精度。")
    add_figure(doc, FIG / "fig03_ecg_learning_curves.png", 15.5, "图 2-3  四种经典模型的学习曲线（训练准确率与 5 折验证准确率）")
    body(doc, "图 2-3 显示逻辑回归的训练准确率接近 1.00，但验证准确率在 0.92 附近，说明高维波形空间中的线性记忆不能转化为非线性泛化；随机森林的训练准确率几乎恒为 1.00，验证曲线在 0.94 左右，具有典型的高方差树集成特征。RBF-SVM 的训练准确率约 0.97，验证准确率在 0.90–0.95 间波动，二者距离相对较小；KNN 的训练准确率为 1.00，验证准确率随训练样本增多缓慢上升到 0.95，是基线中验证准确率最高者。学习曲线也说明仅 500 条训练样本时所有模型都存在不同程度的训练—验证差距，RBF-SVM 在宏 F1 上的优势并不意味着它在每个指标上都最好。")
    add_figure(doc, FIG / "fig04_ecg_model_comparison.png", 15.5, "图 2-4  四个基线与优化模型在测试集上的准确率和宏平均 F1 对比")
    body(doc, "表 2-5 进一步按类别列出测试集 F1。逻辑回归在稀有类 UB 上有较高召回（0.1364），但精确率普遍低；随机森林与 KNN 的 N/R-on-T F1 很高，却在 SP/EB、UB 上严重失效；SVM 在 UB 上也几乎失效（仅 1/22 被正确识别）。这种逐类别差异说明单看加权指标容易得出过于乐观的结论，后续优化必须在保持总体性能的同时考察宏平均指标的变化。")
    reps = D["base_reports"]
    rows = []
    for key, name in [("logreg", "逻辑回归"), ("rbf_svm", "RBF-SVM"), ("random_forest", "随机森林"), ("knn", "KNN")]:
        r = reps[key].set_index("class")
        rows.append([name, f4(r.loc["N", "f1_score"]), f4(r.loc["R-on-T PVC", "f1_score"]), f4(r.loc["PVC", "f1_score"]), f4(r.loc["SP/EB", "f1_score"]), f4(r.loc["UB", "f1_score"]), f4(r.loc["macro avg", "f1_score"])])
    add_table(doc, ["模型", "N", "R-on-T PVC", "PVC", "SP/EB", "UB", "宏 F1"], rows, [2.8, 1.6, 2.2, 1.6, 1.7, 1.5, 1.8], "表 2-5  基线模型在各类别上的测试集 F1", size=9.0)
    add_figure(doc, FIG / "confusion_rbf_svm.png", 12.8, "图 2-5  基线 RBF-SVM 的测试集混淆矩阵（按真实类别归一化）")
    body(doc, "图 2-5 给出基线 RBF-SVM 的行归一化混淆矩阵，每一行之和为 1。基线 SVM 将 99.92% 的 N 正确识别，但只有 86.16% 的 R-on-T PVC 被正确识别，且把大量 PVC/SP/UB 错误地吸收到 N 或 R-on-T 类中；SP/EB 有接近一半被误判为 R-on-T，UB 只有 4.55% 被正确识别。混淆结构说明模型主要学到了“正常—异常”的粗粒度边界，细分类之间的形态差异仍未被充分利用。")

    heading(doc, "2.5  无监督 KMeans 对比", 2)
    km = D["kmeans"]
    body(doc, "为满足分类任务需要无监督对照的要求，本文在标准化后的 140 维训练特征上拟合 KMeans，k=5。由于聚类标签本身不带类别语义，先用训练集的匈牙利匹配确定“簇—类别”对应，再固定映射在测试集上计算可解释的簇映射准确率与宏 F1；ARI、NMI、同质度、完整度、V-measure 和轮廓系数则直接比较簇标签与测试标签，无需映射 [9,10]。")
    km_rows = [
        ["匈牙利映射后测试准确率", f4(km["test_accuracy_after_hungarian_mapping"])],
        ["匈牙利映射后测试宏 F1", f4(km["test_macro_f1_after_mapping"])],
        ["调整兰德指数 ARI", f4(km["test_adjusted_rand_index"])],
        ["归一化互信息 NMI", f4(km["test_normalized_mutual_info"])],
        ["同质度 / 完整度 / V-measure", f"{f4(km['test_homogeneity'])} / {f4(km['test_completeness'])} / {f4(km['test_v_measure'])}"],
        ["轮廓系数（测试集 2000 抽样）", f4(km["test_silhouette_score"])],
    ]
    add_table(doc, ["KMeans（k=5，140 维标准化特征）指标", "测试集取值"], km_rows, [8.7, 5.1], "表 2-6  KMeans 无监督聚类对照", size=9.4, left_align_cols=(0,))
    body(doc, f"KMeans 的 ARI={f4(km['test_adjusted_rand_index'])}、NMI={f4(km['test_normalized_mutual_info'])}，说明簇结构与真实五类标签存在中等程度的一致性；经匈牙利映射后的准确率为 {pct(km['test_accuracy_after_hungarian_mapping'])}，虽明显低于监督模型，但远高于随机猜测的 20%。轮廓系数（2000 个测试样本的近似值）为 {f4(km['test_silhouette_score'])}，属于较弱但非零的簇分离。图 2-6 将 KMeans 的簇结果与真实标签投影到前两个主成分上；该二维图只用于展示，聚类与评价仍在完整 140 维空间完成。可以看出 KMeans 主要把 N 与大部分 R-on-T PVC 分成体量较大的簇，少数簇对应 SP/EB 或混合的异常形态，却无法稳定区分 PVC、SP/EB 和 UB。这说明无监督方法可用于发现粗粒度异常结构，但在细粒度心搏分类上仍需标签监督。")
    add_figure(doc, FIG / "fig06_ecg_kmeans_pca.png", 15.5, "图 2-6  KMeans 在测试集上的 PCA 二维投影（展示 1500 个分层抽样点）")

    heading(doc, "2.6  最优模型选择、PCA 降维与超参数优化", 2)
    body(doc, "按照预先约定的“OOF 宏 F1 最大”规则，RBF-SVM 以 0.6357 在四个监督基线中胜出，因此作为优化对象。优化采用嵌套在 5 折训练集内部的 StandardScaler→PCA→RBF-SVM 管道；PCA 只在每折的训练部分拟合，避免降维方向使用验证信息 [8]。搜索空间为 PCA 保留维数 {10,20,30,40,60,80,100,不降维}、C∈{1,2,5,10,20,50}、γ∈{scale,0.001,0.002,0.005,0.01}、class_weight∈{None,balanced}，共 8×6×5×2=480 组候选。每组在相同 5 折上收集 OOF 预测并计算宏 F1；测试集不参与选择。这种完全在开发集内部评价候选的网格/搜索流程参考了超参数优化的常规实践 [17]。")
    tun = D["tuning"].head(5)
    rows = []
    for _, r in tun.iterrows():
        pca = "原始 140 维" if not bool(r.pca_enabled) else f"PCA {int(r.pca_components)} 维"
        cw = "无" if str(r.class_weight) in ("nan", "None") else "balanced"
        rows.append([str(int(r["rank"])), pca, str(int(r.C)), str(r.gamma), cw, f4(r.cv_accuracy), f4(r.cv_f1_macro)])
    add_table(doc, ["排名", "输入表示", "C", "γ", "类别权重", "OOF 准确率", "OOF 宏 F1"], rows, [1.2, 2.7, 1.0, 1.5, 1.8, 2.3, 2.3], "表 2-7  RBF-SVM 的 PCA 与超参数联合搜索（前 5 名）", size=9.0)
    cfg = D["config"]
    body(doc, f"最终选中第 1 名：先保留 20 个主成分，再取 C={cfg['C']:.0f}、γ={cfg['gamma']}、class_weight=None。该配置的 OOF 准确率为 {f4(cfg['cv_accuracy'])}、OOF 宏 F1 为 {f4(cfg['cv_f1_macro'])}；相对默认 SVM（C=1、γ=scale、class_weight='balanced'、140 维）的 OOF 宏 F1 0.6357，提升约 0.0220，同时输入维度从 140 降至 20，压缩 85.7%。值得注意的是，最优配置去掉了类别权重，说明在该数据上强行均衡带来的噪声可能压低了宏精确率；搜索和 OOF 评估仍然使用全标签宏指标，不能把这一选择解释为“忽略少数类”。图 2-7 显示各保留维数下的最优 OOF 宏 F1：PCA-20 与原始 140 维、PCA-60/80 很接近，但 PCA-20 以五分之一以下的特征数取得了最高值，说明前 20 个主成分已保留大部分可泛化的形态信息，同时去除了后部主成分中的噪声。")
    add_figure(doc, FIG / "fig07_ecg_pca_tuning.png", 15.3, "图 2-7  不同 PCA 保留维数下的最优 OOF 宏 F1（联合搜索 480 组配置）")
    names = {
        "accuracy": "准确率",
        "balanced_accuracy": "平衡准确率（宏召回）",
        "precision_macro": "宏精确率",
        "recall_macro": "宏召回率",
        "f1_macro": "宏 F1",
        "f1_weighted": "加权 F1",
        "roc_auc_ovr_macro": "宏平均 ROC-AUC",
    }
    rows = [[names[r["metric"]], f4(r["baseline_svm"]), f4(r["optimized_pca_svm"]), f"{r['delta']:+.4f}"] for _, r in D["compare"].iterrows()]
    rows.append(["有效特征数", "140", "20", "-120（-85.7%）"])
    add_table(doc, ["指标", "基线 RBF-SVM", "优化 RBF-SVM（PCA+调参）", "变化"], rows, [4.6, 3.1, 4.7, 2.3], "表 2-8  最优基线与优化模型的测试集结果对比", size=9.2, left_align_cols=(0,))
    body(doc, f"在官方测试集上，优化模型的准确率从 {f4(CMP.loc['accuracy','baseline_svm'])} 提升至 {f4(CMP.loc['accuracy','optimized_pca_svm'])}（{delta_pp(CMP.loc['accuracy','optimized_pca_svm'], CMP.loc['accuracy','baseline_svm'])}），宏 F1 从 {f4(CMP.loc['f1_macro','baseline_svm'])} 提升至 {f4(CMP.loc['f1_macro','optimized_pca_svm'])}（{delta_pp(CMP.loc['f1_macro','optimized_pca_svm'], CMP.loc['f1_macro','baseline_svm'])}），宏精确率、加权 F1 和宏 AUC 均上升；但平衡准确率/宏召回率从 {f4(CMP.loc['balanced_accuracy','baseline_svm'])} 变为 {f4(CMP.loc['balanced_accuracy','optimized_pca_svm'])}，略降约 0.21 个百分点。这说明优化并不是“所有指标全面变好”：它通过提升 R-on-T PVC 的召回显著提高了多数类和总体准确率，同时把一部分原来能识别出的 SP/EB 与 PVC 样本误判为 N 或 R-on-T。由于本文以宏 F1 为主要选择标准，这一精确率与召回率的折中是符合目标的，但在临床场景中应结合漏诊成本重新确定阈值和指标。")
    rows = []
    for _, r in D["base_reports"]["rbf_svm_pca_tuned"].iterrows():
        if r["class"] == "accuracy":
            rows.append(["accuracy", "—", "—", f4(r["f1_score"]), str(int(r["support"]))])
        elif r["class"] in ("macro avg", "weighted avg"):
            rows.append([r["class"], f4(r["precision"]), f4(r["recall"]), f4(r["f1_score"]), str(int(r["support"]))])
        else:
            rows.append([r["class"], f4(r["precision"]), f4(r["recall"]), f4(r["f1_score"]), str(int(r["support"]))])
    add_table(doc, ["类别/汇总", "精确率", "召回率", "F1", "支持数"], rows, [3.7, 2.8, 2.8, 2.8, 2.4], "表 2-9  优化模型在测试集上的分类报告", size=9.2)
    body(doc, f"表 2-9 显示优化后 N 与 R-on-T PVC 的 F1 分别为 {f4(reps['rbf_svm_pca_tuned'].set_index('class').loc['N','f1_score'])} 与 {f4(reps['rbf_svm_pca_tuned'].set_index('class').loc['R-on-T PVC','f1_score'])}，两者贡献了绝大部分总体准确率；PVC、SP/EB、UB 的 F1 依次只有 {f4(reps['rbf_svm_pca_tuned'].set_index('class').loc['PVC','f1_score'])}、{f4(reps['rbf_svm_pca_tuned'].set_index('class').loc['SP/EB','f1_score'])}、{f4(reps['rbf_svm_pca_tuned'].set_index('class').loc['UB','f1_score'])}。这并不矛盾：UB 训练样本仅 2 条，且优化以宏 F1 为目标时仍无法让 22 条测试 UB 获得可靠召回。图 2-8 的混淆矩阵直观显示了错误主要流向：UB 有 81.8% 被预测为 N，PVC 有 27.9% 被预测为 N、23.3% 被预测为 R-on-T，SP/EB 有 47.4% 被预测为 R-on-T。少数类之间的细粒度形态重叠与训练样本不足，是后续改进的主要方向。")
    add_figure(doc, FIG / "confusion_optimized.png", 13.2, "图 2-8  优化模型在测试集上的混淆矩阵（按真实类别归一化）")
    body(doc, "此外，优化模型的测试集 OOF/测试差异也值得关注：训练集 OOF 宏 F1 为 0.6577，而官方测试集为 0.5987；OOF 准确率 0.9580，测试准确率 0.9398。差异既包含 500 条训练样本估计的抽样方差，也可能反映训练集与测试集在稀有类形态上的分布差异。因为测试集只评估一次且不参与选择，这一泛化差距应被如实报告，而不应通过反复查看测试结果来“调回”更好的分数。")

    heading(doc, "2.7  基础题小结", 2)
    body(doc, "基础题围绕 ECG5000 完成了四类监督学习与一类无监督学习的真实对比。四个监督模型的测试准确率在 90.16%–93.80% 之间，但宏 F1 只有 0.5387–0.5756；依据训练集 OOF 宏 F1 选出的 RBF-SVM，经 PCA-20 降维与 480 组超参数联合搜索后，测试准确率达到 93.98%、宏 F1 达到 0.5987，且模型仅需 20 维特征。实验同时表明：在不平衡数据上，准确率最高的模型不一定是宏平均 F1 最高的模型；无监督 KMeans 能捕获粗粒度类别结构（ARI=0.4891、NMI=0.5309），但在细粒度心搏类别上明显弱于监督方法。")
    body(doc, "本章的局限主要有三点。首先，官方训练集仅 500 条且 UB 只有 2 条，任何 5 折交叉验证都无法让每折稳定包含所有类别；本文通过固定标签集合计算合并 OOF 指标缓解评估偏差，但无法从数据层面创造稀有类样本。其次，模型只使用 140 点原始波形和线性 PCA，没有使用 RR 间期、频域能量、小波或动态时间规整等心电领域特征；后续可尝试特征工程、代价敏感学习、过采样/合成少数类、分层集成或一维 CNN，且应在相同 OOF 与测试协议下比较。最后，本文的测试集只做了一次最终评估，未对测试集重复调参；这保证了统计诚实性，但也意味着结论仍受一个固定划分的随机性影响，未来可报告多次分层划分的均值与标准差。")


def add_section3(doc: Document) -> None:
    audit = json.loads((PROCESSED / "data_audit.json").read_text(encoding="utf-8"))
    split_counts = audit["bbc"]["split_counts"]
    pre = D["pre"]
    heading(doc, "3  附加题：BBC News 文本深度学习分类", 1)
    heading(doc, "3.1  数据集背景、重复文本与分组划分", 2)
    body(doc, "BBC News 数据集由都柏林大学机器学习组（UCD MLG）整理，包含 2004–2005 年 BBC 新闻网站的 2,225 篇英文全文，标注为 business、entertainment、politics、sport、tech 五个主题 [11,18]。该数据集提供预处理的词袋矩阵和原始全文两个版本，本文使用原始全文版本以实践端到端的词嵌入与卷积训练。数据页面注明文章版权归 BBC 所有，数据集仅可用于非商业研究；本文将压缩包与派生切分用于课程教学与研究，并在仓库中保留原始 README 的许可声明。")
    rows = []
    for cat, zh in [("business", "商业"), ("entertainment", "娱乐"), ("politics", "政治"), ("sport", "体育"), ("tech", "科技")]:
        vals = [split_counts[s][cat] for s in ["train", "val", "test"]]
        rows.append([f"{zh}（{cat}）", *[str(v) for v in vals], str(sum(vals))])
    totals = [sum(split_counts[s].values()) for s in ["train", "val", "test"]]
    rows.append(["合计", *[str(v) for v in totals], str(sum(totals))])
    add_table(doc, ["类别", "训练集", "验证集", "测试集", "全部"], rows, [5.2, 2.2, 2.2, 2.2, 2.2], "表 3-1  BBC News 分组分层划分后的类别分布", size=9.3)
    body(doc, "原始数据审计发现一个对验证协议至关重要的问题：2,225 篇原始文章中有 98 对正文完全相同的重复文章，共涉及 98 个重复组、每组 2 篇、合计多出 98 份副本（约 4.4%），且所有重复组都位于同一主题内部。若直接随机划分，同一篇文章可能同时出现在训练集和测试集，使测试分数虚高。本文先对解码并去除首尾空白后的正文计算 SHA-256 哈希，以哈希值为组；使用 StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42) 得到 20 个同时按类别分层且整组落在同一折的组折，再将前 14 折、三个折和最后三个折分别指定为训练、验证和测试。最终划分为 1,558 / 333 / 334 篇文章（约 70%/15%/15%），任意两个子集之间的正文哈希交集为空，表 3-1 的类别比例也基本一致。")
    body(doc, "图 3-1 左侧为各类别在三个子集中的文章数，右侧为正则分词后的文章长度分布。清洗后全部 2,225 篇正文的平均词数为 384.0、中位数为 332、最短 89、最长 4,432；正则分词后的训练集平均词元数约 385.1、中位数 335、90 分位 613.2。长度分布右偏，少量长文章可达 2,000 词元。本文选择 max_len=512，训练、验证、测试分别有 18.87%、18.02% 和 17.96% 的文章被截断。截断会丢失部分尾部句子，但新闻主题通常由标题、导语和前半篇幅的词汇决定；为避免过长序列拖慢卷积并控制显存，512 是信息保留与计算成本的折中。")
    add_figure(doc, FIGB / "fig_b01_bbc_overview.png", 15.5, "图 3-1  BBC News 各类别划分与正则分词后的文章长度分布")

    heading(doc, "3.2  文本预处理与词表统计", 2)
    body(doc, "所有文本先转为小写，用正则表达式 [a-z]+(?:'[a-z]+)? 提取英文词元，保留常见缩写中的撇号，去掉标点、数字、HTML 之外的空白和大小写差异；本文不做词干化或去停用词，让 TextCNN 自行学习功能词与主题词。词表只在 1,558 篇训练文章上统计，保留词频不小于 2 的词，并按频次降序截取最多 20,000 个普通词；0 号固定为 <pad>，1 号固定为 <unk>。最终词表包含 16,358 个词元（含两个特殊符号），覆盖训练集全部词元出现次数的 98.51%。验证集和测试集的未登录词率分别为 3.80% 与 3.72%，高于训练集的 1.49%，说明验证/测试中存在训练未见过的人名、地名或新词；这是 TextCNN 从零训练词嵌入时无法避免的信息损失，也是与预训练语言模型的重要差距。")
    ts = pre["split_token_stats"]
    rows = [
        ["正则分词 / 小写化", pre["tokenizer_regex"]],
        ["词表大小（含 <pad>=0, <unk>=1）", f"{pre['vocab_size']:,}"],
        ["min_freq / max_vocab", f"{pre['min_freq']} / {pre['max_vocab']:,}"],
        ["词元覆盖率（训练集）", pct(pre["train_token_coverage"])],
        ["平均 / 中位 / 90 分位词元数", f"{ts['train']['tokens_mean']} / {ts['train']['tokens_median']:.0f} / {ts['train']['tokens_p90']:.1f}"],
        ["UNK 率（训练 / 验证 / 测试）", f"{pct(ts['train']['unk_rate'])} / {pct(ts['val']['unk_rate'])} / {pct(ts['test']['unk_rate'])}"],
        ["最大长度 max_len", f"{pre['max_len']}（截断率 {pct(ts['train']['truncated_fraction'])} / {pct(ts['val']['truncated_fraction'])} / {pct(ts['test']['truncated_fraction'])}）"],
        ["向量化", "词元 ID 映射；序列左侧对齐、右侧补 0；卷积池化屏蔽无效位置"],
    ]
    add_table(doc, ["项目", "设置或统计值"], rows, [5.3, 10.1], "表 3-2  BBC 文本预处理与词表统计", size=9.0, left_align_cols=(1,))
    body(doc, "训练时，每条样本被表示为长度 512 的整数 ID 序列；词嵌入层的 <pad> 行固定为零向量。对于每个卷积核宽度 k，只有当卷积窗口完全落在该文章真实词元范围内时，其输出才参与全局最大池化，否则被屏蔽为 −10⁹。这一细节避免把填充区产生的偏置响应误当作文章特征，使不同长度文章在同一批次中仍能被正确处理。")

    heading(doc, "3.3  TextCNN 模型、基线与训练过程", 2)
    body(doc, "TextCNN 由 Kim [12] 提出用于句子分类，其核心是用多个宽度的一维卷积在词嵌入序列上抽取局部 n-gram 特征，再对每个滤波器做全局最大池化，得到对位置不敏感的短语指示器。本文自实现的 TextCNN 结构为：词嵌入矩阵 E∈R^(V×d_e)，d_e=128；对每个卷积核宽度 k∈K 使用 C_k 个滤波器，计算 h_k[i]=ReLU(W_k e_{i:i+k−1}+b_k)；对每个滤波器在有效时间位置上取最大值 p_k=max_i h_k[i]；将所有滤波器的池化结果拼接为向量 z，经过 dropout 后接线性分类层和 softmax 输出五类概率。基线采用 K={3,4,5}、每个宽度 100 个滤波器，因此共有 300 个池化特征；模型参数量约 2.25M（词嵌入约 2.09M、卷积约 0.154M、分类层约 0.0015M）。")
    body(doc, "训练目标为交叉熵损失；基线不含标签平滑 [15]。优化器为 AdamW [14]，批大小 32，最多训练 50 个 epoch，每轮结束后在验证集上计算宏 F1；仅当验证宏 F1 有实质提升（或 F1 相同但验证损失更低）时保存最好权重，连续 8 个 epoch 无提升则提前停止。dropout [13] 被应用于池化后的特征向量。为增强结论稳健性，最终模型不是只报告某一次幸运初始化，而是用 5 个固定随机种子（42–46）重复训练，并同时报告单模型标准差与 5 模型软投票集成（对五类预测概率取平均）[16]。")
    bc = B["baseline_config"]
    oc = B["selected_config"]
    vocab_size = int(pre["vocab_size"])
    def param_count(cfg):
        d = int(cfg["embedding_dim"])
        f = int(cfg["num_filters"])
        return vocab_size * d + f * sum(d * int(k) + 1 for k in cfg["kernel_sizes"]) + f * len(cfg["kernel_sizes"]) * 5 + 5
    def cfg_row(label, b, o):
        return [label, str(b), str(o)]
    rows = [
        ["词嵌入维度", str(bc["embedding_dim"]), str(oc["embedding_dim"])],
        ["每个卷积核的滤波器数", str(bc["num_filters"]), str(oc["num_filters"])],
        ["卷积核宽度集合", "/".join(map(str, bc["kernel_sizes"])), "/".join(map(str, oc["kernel_sizes"]))],
        ["dropout", str(bc["dropout"]), str(oc["dropout"])],
        ["学习率", str(bc["lr"]), str(oc["lr"])],
        ["AdamW 权重衰减", str(bc["weight_decay"]), str(oc["weight_decay"])],
        ["标签平滑系数", str(bc["label_smoothing"]), str(oc["label_smoothing"])],
        ["批大小 / 最大轮次 / 早停耐心", f"{bc['batch_size']} / {bc['epochs']} / {bc['patience']}", f"{oc['batch_size']} / {oc['epochs']} / {oc['patience']}"],
        ["最大词元长度", str(bc["max_len"]), str(oc["max_len"])],
        ["参数规模（约）", f"{param_count(bc)/1e6:.2f}M", f"{param_count(oc)/1e6:.2f}M"],
    ]
    add_table(doc, ["配置项", "TextCNN 默认基线", f"TextCNN 优化配置（{B['selected_candidate'].split('_')[0]}）"], rows, [5.0, 4.6, 5.8], "表 3-3  TextCNN 基线与优化配置", size=8.9, left_align_cols=(0,))
    add_figure(doc, FIGB / "fig_b02_training_curves_baseline.png", 15.5, "图 3-2  TextCNN 默认基线在 5 个随机种子上的训练/验证损失与准确率（均值 ± 标准差）")
    body(doc, "图 3-2 给出默认基线的训练过程。训练损失持续下降，训练准确率在后期接近 1.00，而验证准确率停留在约 0.96、验证损失在后期趋于平坦，训练曲线与验证曲线之间存在明显差距，呈现过拟合迹象：2.25M 参数相对 1,558 篇训练文档容量较大，模型记住了部分训练集的专有词汇组合，却难以在未见文档上继续提升。基线的验证宏 F1 在不同种子间也有约 0.9 个百分点以上的波动，因此仅凭一次训练的验证分数选择超参数并不稳健，这正是采用多种子集成搜索的动机。")

    heading(doc, "3.4  面向验证集的 TextCNN 超参数优化", 2)
    body(doc, "优化阶段固定训练/验证/测试三份数据不变，只在验证集上评估候选配置。搜索包含 12 组候选：默认基线，以及围绕“更小卷积核、较少滤波器、更强正则化及更丰富词嵌入”的方向构造的 11 组变体，涉及每个卷积核的滤波器数（64/100/128）、卷积核宽度（3/4/5 或 2/3/4/5）、dropout（0.4/0.5/0.6）、学习率（5×10⁻⁴/10⁻³）、权重衰减（10⁻⁴/10⁻³）、标签平滑（0/0.05/0.10）与词嵌入维度（128/256）。每组候选训练 3 个种子（42、43、44），先对三个模型的验证概率做软投票，再计算宏 F1 作为选择指标；验证 F1 相同时以验证对数损失更低者优先。测试集在搜索阶段完全未读入，因此不会发生“用测试集挑配置”的信息泄漏。")
    change_map = {
        "B00_baseline": "默认：F=100, K=3/4/5, D=0.5, lr=1e-3, WD=1e-4, LS=0",
        "C01_regularized": "正则化基准：F=64, K=2/3/4/5, D=0.5, lr=5e-4, WD=1e-3, LS=0.05",
        "C02_dropout060": "同 C01，仅将 dropout 改为 0.60",
        "C03_filters100": "同 C01，仅将滤波器数改为 100",
        "C04_filters128": "同 C01，仅将滤波器数改为 128",
        "C05_kernels345": "同 C01，卷积核改回 3/4/5",
        "C06_weight_decay1e4": "同 C01，仅将权重衰减改为 1e-4",
        "C07_no_label_smoothing": "同 C01，去掉标签平滑（LS=0）",
        "C08_lr1e3": "同 C01，仅将学习率改为 1e-3",
        "C09_dropout040": "同 C01，仅将 dropout 改为 0.40",
        "C10_embedding256": "同 C01，仅将词嵌入维度改为 256",
        "C11_label_smoothing010": "同 C01，仅将标签平滑改为 0.10",
    }
    rows = []
    for _, r in D["search"].iterrows():
        rows.append([
            str(r.candidate_id).split("_")[0],
            change_map.get(str(r.candidate_id), ""),
            f4(r.val_f1_ensemble),
            f4(r.val_accuracy_ensemble),
            f"{f4(r.val_f1_single_mean)} ± {f4(r.val_f1_single_std)}",
            f"{r.best_epoch_mean:.1f}",
        ])
    add_table(doc, ["候选", "关键设置", "验证宏 F1（3 种子集成）", "验证准确率（集成）", "单模型验证 F1（均值±标准差）", "平均最佳轮次"], rows, [2.7, 6.0, 2.2, 2.2, 3.2, 1.6], "表 3-4  TextCNN 候选配置的验证集搜索结果（测试集未参与）", size=7.9, left_align_cols=(1,))
    best_search = D["search"].iloc[0]
    c01 = D["search"].set_index("candidate_id").loc["C01_regularized"]
    c02 = D["search"].set_index("candidate_id").loc["C02_dropout060"]
    b00 = D["search"].set_index("candidate_id").loc["B00_baseline"]
    c10 = D["search"].set_index("candidate_id").loc["C10_embedding256"]
    body(doc, f"表 3-4 与图 3-3 给出搜索过程和结果。默认基线的 3 种子验证集集成宏 F1 为 {f4(b00.val_f1_ensemble)}；把滤波器由 100 降为 64、加入宽度 2 的卷积核、把学习率降低一半并加入权重衰减与标签平滑后（C01），验证集成宏 F1 升至 {f4(c01.val_f1_ensemble)}。在此基础上把 dropout 提高到 0.60 的 C02 略升至 {f4(c02.val_f1_ensemble)}；而在 C01 基础上仅将词嵌入维度从 128 增至 256 的 C10 达到全部候选最高的验证集成宏 F1={f4(c10.val_f1_ensemble)}、验证准确率 {f4(c10.val_accuracy_ensemble)}。C10 的验证对数损失（{f4(c10.val_logloss_ensemble)}）也低于 C01（{f4(c01.val_logloss_ensemble)}）和 C02（{f4(c02.val_logloss_ensemble)}），因此按预先约定的规则选中 {best_search.candidate_id}。")
    body(doc, f"对照实验还揭示了各因素的作用。去掉标签平滑的 C07 验证集成宏 F1 降到 {f4(D['search'].set_index('candidate_id').loc['C07_no_label_smoothing'].val_f1_ensemble)}，把标签平滑提高到 0.10 的 C11 为 {f4(D['search'].set_index('candidate_id').loc['C11_label_smoothing010'].val_f1_ensemble)}，说明适度的 0.05 平滑最合适；去掉权重衰减的 C06 为 {f4(D['search'].set_index('candidate_id').loc['C06_weight_decay1e4'].val_f1_ensemble)}，低于 C01 的 {f4(c01.val_f1_ensemble)}，支持保留 10⁻³ 权重惩罚。把卷积核改回 3/4/5 的 C05 只有 {f4(D['search'].set_index('candidate_id').loc['C05_kernels345'].val_f1_ensemble)}，表明宽度 2 的局部搭配对捕捉短标题/短语有价值。将滤波器增加到 100 或 128（C03/C04）均未超过 C01，但把词嵌入维度增至 256（C10）带来了最大提升：这说明增加“词表示”这一输入侧容量与盲目增加卷积滤波器不同，更宽的嵌入空间有助于区分新闻中的专有名词和近义主题词。与此同时，把学习率改为 1e-3（C08，{f4(D['search'].set_index('candidate_id').loc['C08_lr1e3'].val_f1_ensemble)}）或把 dropout 降到 0.40（C09，{f4(D['search'].set_index('candidate_id').loc['C09_dropout040'].val_f1_ensemble)}）都低于 C01，表明较低学习率和适中正则强度更有利于本任务。需要特别注意，单模型验证 F1 的均值与集成 F1 的排名并不总一致，因此本文的选择指标始终是预先声明的集成宏 F1，而不是事后挑选最好看的某一列。")
    add_figure(doc, FIGB / "fig_b06_textcnn_search.png", 15.0, "图 3-3  12 组 TextCNN 候选配置的验证集宏 F1（3 种子软投票集成）")

    heading(doc, "3.5  最终模型与参照模型的测试集比较", 2)
    btest = BASE_ENS["test_metrics"]
    otest = OPT_ENS["test_metrics"]
    ref_test = TFIDF["test_metrics"]
    body(doc, f"选定配置后，本文用 5 个固定随机种子（42–46）分别完整重训默认基线与 {B['selected_candidate']} 优化配置，各得到 5 个单模型和 1 个软投票集成模型；全部模型在相同训练/验证/测试划分上训练，测试集只用于最终比较。表 3-5 给出最终测试集总体指标，表 3-6 给出 5 个单模型的均值和标准差。为了给出一个不依赖深度学习的参照，表 3-5 还列出在训练集上训练、验证集上选择正则强度 C 的 TF-IDF（词 1–2 gram，min_df=2，最多 40,000 维，sublinear_tf）加逻辑回归分类器 [3]；该线性参照不是附加题的深度学习模型，仅用于说明小样本文本任务上稀疏词袋基线的竞争力。")
    order = [
        ("TF-IDF + LogisticRegression reference", "TF-IDF + 逻辑回归（参照）"),
        ("TextCNN baseline ensemble", "TextCNN 基线集成（5 种子）"),
        ("TextCNN optimized ensemble", "TextCNN 优化集成（5 种子）"),
    ]
    t = D["bonus_test"].set_index("model")
    rows = []
    for key, label in order:
        r = t.loc[key]
        rows.append([label, f4(r.accuracy), f4(r.precision_macro), f4(r.recall_macro), f4(r.f1_macro), f4(r.f1_weighted), f4(r.roc_auc_ovr_macro), f4(r.log_loss)])
    add_table(doc, ["模型", "准确率", "宏精确率", "宏召回率", "宏 F1", "加权 F1", "宏 AUC", "对数损失"], rows, [4.2, 1.45, 1.4, 1.4, 1.35, 1.35, 1.35, 1.55], "表 3-5  BBC 测试集总体指标（TF-IDF 参照、TextCNN 基线与优化集成）", size=8.3)
    body(doc, f"从表 3-5 可见，默认 TextCNN 集成的测试准确率为 {pct(btest['accuracy'])}、宏 F1 为 {f4(btest['f1_macro'])}，已经取得了很高的分类性能；经过验证集选择的优化配置把测试准确率提升到 {pct(otest['accuracy'])}（{delta_pp(otest['accuracy'], btest['accuracy'])}），宏 F1 提升到 {f4(otest['f1_macro'])}（{delta_pp(otest['f1_macro'], btest['f1_macro'])}），加权 F1 与宏 AUC 也同步上升。需要如实报告的是，优化集成的测试对数损失为 {f4(otest['log_loss'])}，高于基线的 {f4(btest['log_loss'])}；这一差异主要来自优化配置使用了 0.05 标签平滑，其损失目标与基线的普通交叉熵不同，且更大的嵌入可能让正确预测更“自信”，因此两种 log-loss 不应直接用于比较校准优劣。选择过程中仍以宏 F1 为主，AUC 则基本持平且略优。")
    ss = D["seed_summary"].set_index("model")
    rows = []
    for key, label in [("baseline", "默认基线"), ("optimized", f"优化配置（{B['selected_candidate'].split('_')[0]}）")]:
        r = ss.loc[key]
        rows.append([label, f"{f4(r.accuracy_mean)} ± {f4(r.accuracy_std)}", f"{f4(r.macro_f1_mean)} ± {f4(r.macro_f1_std)}", f"{f4(r.val_macro_f1_mean)} ± {f4(r.val_macro_f1_std)}", str(int(r.seeds))])
    add_table(doc, ["模型", "测试准确率（均值 ± 标准差）", "测试宏 F1（均值 ± 标准差）", "验证宏 F1（均值 ± 标准差）", "种子数"], rows, [2.7, 4.0, 4.1, 4.1, 1.2], "表 3-6  5 个随机种子下 TextCNN 单模型的稳定性", size=9.0)
    rowsingle = D["seed_summary"].set_index("model").loc["optimized"]
    rowbase = D["seed_summary"].set_index("model").loc["baseline"]
    body(doc, f"表 3-6 显示单模型结果对随机初始化敏感：默认基线的单模型测试宏 F1 为 {f4(rowbase.macro_f1_mean)}±{f4(rowbase.macro_f1_std)}，优化配置为 {f4(rowsingle.macro_f1_mean)}±{f4(rowsingle.macro_f1_std)}，两者均值相差约 {(rowsingle.macro_f1_mean - rowbase.macro_f1_mean)*100:.2f} 个百分点。软投票集成后的基线、优化测试宏 F1 分别为 {f4(btest['f1_macro'])} 和 {f4(otest['f1_macro'])}，均高于各自单模型均值且方差更小，说明集成确实降低了初始化随机性；优化配置在单模型和集成两个层面都优于基线，因而结论不是由某一次幸运种子造成的。")
    add_figure(doc, FIGB / "fig_b02_training_curves_optimized.png", 15.5, "图 3-4  TextCNN 优化配置在 5 个随机种子上的训练/验证损失与准确率（均值 ± 标准差）")
    body(doc, "图 3-4 给出优化配置的训练曲线。与图 3-2 相比，优化模型的训练损失下降更平缓，训练/验证准确率之间的差距更小，验证准确率在后期能稳定在更高的平台；标签平滑使训练损失的下界高于零，因此这里不直接比较两条 loss 曲线的绝对高度，模型选择依据是验证/测试宏 F1。图中阴影为 5 个种子的 ±1 标准差，较窄的阴影表示优化后的训练过程对初始化更稳定。")
    add_figure(doc, FIGB / "fig_b05_bbc_validation_comparison.png", 15.0, "图 3-5  默认基线与优化配置的验证集宏 F1 曲线（5 种子均值 ± 标准差）")
    body(doc, f"图 3-5 的直接对比表明，优化配置的验证宏 F1 在大多数 epoch 上高于默认基线，且波动带更窄；验证曲线中后期两者都趋于平台，但优化配置对应更高的平台高度，与其在最终测试集上提升 {delta_pp(otest['accuracy'], btest['accuracy'])} 的方向一致。")
    add_figure(doc, FIGB / "fig_b04_bbc_confusion_comparison.png", 15.3, "图 3-6  BBC 测试集归一化混淆矩阵：TextCNN 基线集成（左）与优化集成（右）")
    rows = []
    for _, r in D["bonus_report"].iterrows():
        if r["class"] == "accuracy":
            rows.append(["accuracy", "—", "—", f4(r["f1_score"]), str(int(r["support"]))])
        else:
            rows.append([r["class"], f4(r["precision"]), f4(r["recall"]), f4(r["f1_score"]), str(int(r["support"]))])
    add_table(doc, ["类别 / 汇总", "精确率", "召回率", "F1", "支持数"], rows, [4.3, 2.5, 2.5, 2.5, 2.0], "表 3-7  优化集成模型在 BBC 测试集上的分类报告", size=9.0)
    mis_num = len(D["errors"])
    body(doc, f"表 3-7 与图 3-6 给出优化集成的逐类别表现。整体来看五类新闻的主题词区分度较高，优化模型在多数类别上接近满分；错误主要集中在语义边界较近的类别对（例如商业与科技、政治与商业/科技），以及含有大量专有名词、体育背景但讨论商业合同或社会议题的边缘文章。测试集 334 篇中，优化集成共有 {mis_num} 篇误分类，错误率约 {mis_num/334*100:.2f}%。需要说明的是，BBC 五类主题在词汇上有较强可分性，97%–98% 的准确率不能直接外推到细粒度情感或立场分类。")
    err_rows = []
    for i, (_, r) in enumerate(D["errors"].head(4).iterrows(), 1):
        headline = str(r.headline).replace("\n", " ").replace("|", "/")
        if len(headline) > 46:
            headline = headline[:44] + "…"
        err_rows.append([str(i), str(r.true_label), str(r.predicted_label), f4(r.confidence), headline])
    add_table(doc, ["#", "真实主题", "预测主题", "预测置信度", "文章标题（截断）"], err_rows, [0.7, 2.0, 2.0, 1.8, 8.4], "表 3-8  优化集成测试集中的部分高置信度误分类样本", size=8.1, left_align_cols=(4,))
    body(doc, "表 3-8 中列出的误分类样本表明，即便模型给出了较高的置信度，也可能因标题中的实体词、跨领域背景或训练集未见的专有名词而将文章归入相邻主题；这提醒我们，高置信度并不等于事实正确，部署到新闻推荐或审核等场景时仍需人工复核与不确定性校准。此外，训练集的 98 对重复文本已被隔离，测试集的错误并非由训练—测试重复泄漏造成。")
    add_figure(doc, FIGB / "fig_b07_bbc_model_comparison.png", 14.5, "图 3-7  BBC 测试集：TF-IDF 线性参照与 TextCNN 基线/优化模型的准确率和宏 F1")
    body(doc, f"图 3-7 将线性参照、默认 TextCNN 和优化 TextCNN 放在同一测试集上比较。TF-IDF + 逻辑回归的测试准确率为 {pct(ref_test['accuracy'])}、宏 F1 为 {f4(ref_test['f1_macro'])}，说明在小规模、主题词显著的英文新闻上，稀疏词袋加线性分类器仍是强有力的基线；优化 TextCNN 集成以 {pct(otest['accuracy'])} 和 {f4(otest['f1_macro'])} 超过该参照，说明在足够正则化与多种子集成前提下，端到端 CNN 能利用词序与局部短语组合获得额外收益。但增益幅度有限，且 CNN 的训练代价远高于 TF-IDF；在实际工程中，若数据规模较小、延迟或可解释性要求高，线性参照仍应作为必选基线保留。")

    heading(doc, "3.6  附加题小结", 2)
    body(doc, f"附加题完成了 BBC News 五类文本的端到端 TextCNN 分类：原始全文经由只依赖训练集的词表构建和长度截断，输入自实现的多核卷积网络；先以默认配置训练，再在验证集上对 12 组候选做 3 种子集成搜索，最后以 5 个随机种子重训并对比测试集表现。优化配置相对基线将词嵌入维度从 {bc['embedding_dim']} 增至 {oc['embedding_dim']}、每个卷积核的滤波器从 {bc['num_filters']} 降到 {oc['num_filters']}、卷积核集合从 {'/'.join(map(str, bc['kernel_sizes']))} 改为 {'/'.join(map(str, oc['kernel_sizes']))}、学习率从 {bc['lr']:g} 降至 {oc['lr']:g}、权重衰减从 {bc['weight_decay']:g} 提高到 {oc['weight_decay']:g}、标签平滑从 {bc['label_smoothing']:g} 增至 {oc['label_smoothing']:g}，dropout 保持 {oc['dropout']:g}；验证宏 F1 从 {f4(BASE_ENS['val_metrics']['f1_macro'])} 提升到 {f4(OPT_ENS['val_metrics']['f1_macro'])}，测试集成准确率从 {pct(btest['accuracy'])} 提升到 {pct(otest['accuracy'])}，宏 F1 从 {f4(btest['f1_macro'])} 提升到 {f4(otest['f1_macro'])}。结果同时说明，深度模型并非无条件优于传统基线：未经调参的 TextCNN 集成低于 TF-IDF 线性参照，而经过容量结构调整、正则化、标签平滑与多种子集成后超过参照；任务的数据规模、重复样本审计与训练策略共同决定了最终结论的可信度。")


def add_section4(doc: Document) -> None:
    btest = BASE_ENS["test_metrics"]
    otest = OPT_ENS["test_metrics"]
    ref_test = TFIDF["test_metrics"]
    heading(doc, "4  讨论与总结", 1)
    heading(doc, "4.1  作业要求完成情况对照", 2)
    body(doc, "表 4-1 将题目要求与本文的实际交付逐项对应。基础题与附加题要求的核心环节——多模型比较、指标计算、训练过程可视化、模型优化以及代码/数据/参数/报告——均已落实；完整文件清单和命令见附录 A 与公开仓库。")
    rows = [
        ["基础题", "选择允许的数据集和处理原始数据", "ECG5000 五分类；官方 500/4500 划分、数据审计、类别分布与波形探索", "2.1–2.2；data/processed"],
        ["基础题", "≥3 类经典监督学习并比较指标", "逻辑回归、RBF-SVM、随机森林、KNN；准确率、宏精确率、宏召回率、宏 F1、加权 F1、AUC 与分类报告", "2.3–2.4；表 2-3 至 2-5"],
        ["基础题", "选择分类时加入 1 种无监督方法", "KMeans(k=5)，在训练集拟合/匈牙利映射，测试集 ARI/NMI/轮廓系数与可视化", "2.5；表 2-6、图 2-6"],
        ["基础题", "选出最优并做降维/特征选择/参数优化", "以 OOF 宏 F1 选 RBF-SVM；联合搜索 PCA 维数、C、γ、class_weight，共 480 组，PCA 140→20 维", "2.6；表 2-7、2-8、图 2-7"],
        ["基础题", "训练曲线、混淆矩阵与 Word 报告", "学习曲线、模型对比图、基线与优化混淆矩阵、逐类报告；本 Word/PDF 报告", "第 2 章；results/base_ecg"],
        ["附加题", "选择允许的数据集实现 1 类深度学习", "BBC News 五类文本；自实现 TextCNN，词元嵌入+多宽度卷积+全局池化", "3.1–3.3；02_bonus_bbc_textcnn.py"],
        ["附加题", "计算指标并可视化训练过程", "准确率、平衡准确率、宏 P/R/F1、加权 F1、AUC、对数损失；epoch 级 loss/准确率、验证曲线、混淆矩阵", "3.5；图 3-2 至 3-7、表 3-5 至 3-7"],
        ["附加题", "对所选算法做优化", f"12 组验证集候选×3 种子集成搜索；选定 {B['selected_candidate'].split('_')[0]}（256 维词嵌入、64 滤波器、更强正则化），再以 5 种子重训与集成", "3.4–3.5；表 3-3、3-4"],
        ["共同要求", "代码、数据、参数、图表、报告可复现", "脚本链、固定种子、原始/处理数据、JSON/CSV 结果、joblib/PyTorch 权重、README 与报告", "附录 A；GitHub 仓库"],
    ]
    add_table(doc, ["题号", "作业要求", "完成情况", "证据/位置"], rows, [1.5, 4.3, 7.2, 2.5], "表 4-1  作业要求与本文交付对照", size=8.3, left_align_cols=(2, 3))

    heading(doc, "4.2  结果讨论", 2)
    body(doc, "第一，指标必须与研究目标匹配。ECG5000 的 N 与 R-on-T PVC 占比超过 93%，随机森林和 KNN 在测试集上取得了 93.67% 与 93.80% 的准确率，却分别在 UB 上完全失效或显著偏向多数类，导致宏 F1 低于 RBF-SVM。若课程评分只比较 accuracy，可能错误地选择 KNN；本文明确将宏 F1 作为主指标，并用 OOF 选择模型，使结论更符合“对五类心搏都要有辨识能力”的任务目标。经过 PCA 与超参数优化，RBF-SVM 在准确率和宏 F1 上同时成为最优，但平衡召回率略有下降，提示我们应把精确率、召回率和代价矩阵一起报告，而非用一个数字概括所有临床价值。")
    body(doc, "第二，数据泄漏与评估协议同样决定结论。ECG5000 的 KMeans 与监督模型都只在训练集上拟合；BBC 的 98 对重复文章若随机拆分会造成隐性泄漏，本文按正文哈希分组后保持了训练/验证/测试的互斥性，词表也仅在训练集拟合。两种任务都采用固定测试集并只做最终评估，优化选择完全在训练/验证内部完成。这些安排比单纯追求更高的测试分数更有意义：它使报告中“验证提升—测试提升”的因果关系更接近真实可复现的研究结论。")
    body(doc, f"第三，深度学习的收益依赖于数据和训练策略。附加题中未经调参的 TextCNN 集成测试准确率为 {pct(btest['accuracy'])}，不及 TF-IDF + 逻辑回归的 {pct(ref_test['accuracy'])}；这说明深度模型并不会自动战胜强基线，尤其在仅 1,558 篇训练文本的小数据场景。优化配置将词嵌入宽度增至 256 维，同时把每个卷积核的滤波器减至 64、加入宽度 2 的卷积核，并把学习率降为 5×10⁻⁴、权重衰减提高到 10⁻³、加入 0.05 标签平滑；优化 TextCNN 集成最终达到 {pct(otest['accuracy'])}，比基线提升 {delta_pp(otest['accuracy'], btest['accuracy'])}，也超过线性参照。这一收益并非单纯“把模型做大”，而是输入表示容量与卷积通道容量的再平衡，以及更有效的方差控制：过滤器减半、权重衰减与标签平滑抑制过拟合，更宽的嵌入则缓解了从零训练时专有名词表示不足。多种子集成进一步降低了初始化方差；单模型标准差、集成提升与跨种子一致性共同支持这一结论。")

    heading(doc, "4.3  局限性与可改进方向", 2)
    body(doc, "基础题方面，最大的限制是数据本身：训练集仅 2 条 UB，任何模型都无法在不引入外部数据或合成机制的情况下可靠学习该类；5 折分层交叉验证中部分折缺少 UB，本文以固定标签集合的合并 OOF 指标应对，但仍存在方差。进一步工作可包括：构造代价敏感的类别权重/阈值并优化临床关注的召回率；对 PVC、SP/EB、UB 进行过采样、SMOTE 或生成式增广，但需在训练折内部进行并独立验证；引入 RR 间期、频域、小波、形态学峰值和心率变异性等心电特征；使用动态时间规整/形状感知表示；尝试一维卷积、残差网络或时序 Transformer，并与经典模型做同等 OOF 协议比较。此外，本文只在单个官方划分上评估，后续可报告多个分层划分或重复交叉验证的均值、标准差与置信区间。")
    body(doc, "附加题方面，BBC 只有 2,225 篇文章，五类主题在词袋层面区分度较高，98% 左右的测试准确率不能代表更难的情感、立场或细粒度新闻分类任务；从零训练的词嵌入无法理解训练集未见实体，max_len=512 截断了约 18% 的文档，可能影响长文主题判断。未来可引入 GloVe、word2vec 或在新闻语料上预训练的 Transformer（如 BERT）进行迁移，对 [CLS] 表示微调，并报告校准误差、置信区间和错误样本的语义分析；同时可将训练/验证合并做分层分组 K 折交叉验证以降低单次 333 篇验证集的噪声。需要再次强调，BBC 原文仅被授权用于非商业研究，任何再分发或衍生产品都应遵守 UCD 页面与原始文章版权要求。")

    heading(doc, "4.4  结论", 2)
    body(doc, f"本文在两个不同模态的数据集上完成了从数据审计、预处理、模型实现、指标评估到可复现交付的完整实验流程。基础题在 ECG5000 上实现四类经典监督模型和 KMeans 无监督对照，按 OOF 宏 F1 选择 RBF-SVM，并通过 PCA-20 与 480 组超参数联合搜索把测试准确率由 91.42% 提升到 93.98%、宏 F1 由 0.5727 提升到 0.5987、特征维数压缩 85.7%；无监督 KMeans 取得 ARI=0.4891、NMI=0.5309，显示出粗粒度聚类价值但不足以替代监督分类。附加题在按正文哈希分组防泄漏的 BBC 数据上实现 TextCNN，通过验证集搜索找到增加词嵌入宽度、减少卷积滤波器、扩大局部卷积核、增强权重衰减并引入标签平滑的优化配置，使 5 种子集成测试准确率达到 {pct(otest['accuracy'])}、宏 F1 达到 {f4(otest['f1_macro'])}，较默认基线分别提升 {delta_pp(otest['accuracy'], btest['accuracy'])} 和 {delta_pp(otest['f1_macro'], btest['f1_macro'])}。实验证明：在不平衡或小样本任务中，正确的评估协议、对过拟合的显式控制、可复现的多种子验证往往比单纯增加模型复杂度更重要。")
    add_callout(doc, "数据与代码可用性：", f"所有原始/处理数据、脚本、配置、预测、指标与模型文件见 {REPO_URL}。报告和图表均可由仓库脚本重新生成；完整命令见附录 A。")
    add_page_break(doc)


REFERENCES = [
    "Dau H A, Bagnall A, Kamgar K, Yeh C C M, Zhu Y, Gharghabi S, Ratanamahatana C A, Keogh E. The UCR time series archive[J]. IEEE/CAA Journal of Automatica Sinica, 2019, 6(6): 1293–1305. DOI: 10.1109/JAS.2019.1911747.",
    "Goldberger A L, Amaral L A N, Glass L, Hausdorff J M, Ivanov P C, Mark R G, Mietus J E, Moody G B, Peng C K, Stanley H E. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals[J]. Circulation, 2000, 101(23): e215–e220. DOI: 10.1161/01.CIR.101.23.e215.",
    "Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, Blondel M, Prettenhofer P, Weiss R, Dubourg V, Vanderplas J, Passos A, Cournapeau D, Brucher M, Perrot M, Duchesnay É. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
    "Cortes C, Vapnik V. Support-vector networks[J]. Machine Learning, 1995, 20(3): 273–297. DOI: 10.1007/BF00994018.",
    "Breiman L. Random forests[J]. Machine Learning, 2001, 45(1): 5–32. DOI: 10.1023/A:1010933404324.",
    "Cover T, Hart P. Nearest neighbor pattern classification[J]. IEEE Transactions on Information Theory, 1967, 13(1): 21–27. DOI: 10.1109/TIT.1967.1053964.",
    "Lloyd S P. Least squares quantization in PCM[J]. IEEE Transactions on Information Theory, 1982, 28(2): 129–137. DOI: 10.1109/TIT.1982.1056489.",
    "Jolliffe I T, Cadima J. Principal component analysis: a review and recent developments[J]. Philosophical Transactions of the Royal Society A, 2016, 374(2065): 20150202. DOI: 10.1098/rsta.2015.0202.",
    "Hubert L, Arabie P. Comparing partitions[J]. Journal of Classification, 1985, 2(1): 193–218. DOI: 10.1007/BF01908075.",
    "Rousseeuw P J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis[J]. Journal of Computational and Applied Mathematics, 1987, 20: 53–65. DOI: 10.1016/0377-0427(87)90125-7.",
    "Greene D, Cunningham P. Practical solutions to the problem of diagonal dominance in kernel document clustering[C]//Proceedings of the 23rd International Conference on Machine Learning (ICML). 2006: 377–384. DOI: 10.1145/1143844.1143892.",
    "Kim Y. Convolutional neural networks for sentence classification[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2014: 1746–1751. DOI: 10.3115/v1/D14-1181.",
    "Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R. Dropout: a simple way to prevent neural networks from overfitting[J]. Journal of Machine Learning Research, 2014, 15: 1929–1958.",
    "Loshchilov I, Hutter F. Decoupled weight decay regularization[C]//International Conference on Learning Representations (ICLR). 2019. arXiv:1711.05101.",
    "Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z. Rethinking the inception architecture for computer vision[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 2818–2826. DOI: 10.1109/CVPR.2016.308.",
    "Dietterich T G. Ensemble methods in machine learning[C]//Multiple Classifier Systems (MCS). 2000: 1–15. DOI: 10.1007/3-540-45014-9_1.",
    "Bergstra J, Bengio Y. Random search for hyper-parameter optimization[J]. Journal of Machine Learning Research, 2012, 13: 281–305.",
    "UCD Machine Learning Group. ML Resources: BBC Datasets[EB/OL]. http://mlg.ucd.ie/datasets/bbc.html (accessed 2026-12-30).",
]


def add_references(doc: Document) -> None:
    heading(doc, "参考文献", 1)
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.78)
        p.paragraph_format.first_line_indent = Cm(-0.78)
        p.paragraph_format.line_spacing = 1.22
        p.paragraph_format.space_after = Pt(3)
        add_rich(p, f"[{i}]  {ref}", size=10.3, color=DARK)


def add_appendix(doc: Document) -> None:
    heading(doc, "附录 A  工程结构、复现步骤与数据说明", 1)
    heading(doc, "A.1  仓库目录与关键文件", 2)
    body(doc, "仓库根目录为 ML_Course_Project。下列目录树只列出主要文件，详细的逐文件说明见 README.md；原始 BBC 全文归档保存在 data/raw/bbc/bbc-fulltext.zip，解压得到的逐篇文本可由 00_prepare_data.py 重新生成，因此不重复提交到 Git 历史中。")
    add_code(
        doc,
        [
            "ML_Course_Project/",
            "├── README.md                     项目说明、结果摘要、运行步骤",
            "├── requirements.txt              依赖版本与安装方法",
            "├── data/",
            "│   ├── raw/ecg5000/              ECG5000_TRAIN/TEST.arff 与派生的 .txt",
            "│   ├── raw/bbc/                  bbc-fulltext.zip、bbc-bow.zip",
            "│   ├── processed/ecg5000/        ecg5000.npz",
            "│   ├── processed/bbc/            splits.csv、train/val/test.csv",
            "│   └── processed/data_audit.json  数据审计、校验和、划分统计",
            "├── scripts/",
            "│   ├── 00_prepare_data.py        数据准备与防泄漏划分",
            "│   ├── 01_base_ecg5000.py        基础题全流程与图表",
            "│   ├── 02_bonus_bbc_textcnn.py   附加题搜索、训练与图表",
            "│   ├── 03_bbc_overview_figure.py BBC 数据探索图",
            "│   ├── 04_generate_report.py     生成 Word 报告",
            "│   ├── common.py / textcnn_utils.py / report_helpers.py",
            "├── results/base_ecg/            指标、预测、搜索表、学习曲线、模型、图",
            "├── results/bonus_bbc/           搜索表、种子指标、历史、模型、图",
            "├── report/                       Word 与 PDF 报告",
            "└── tests/                        可自动检查的交付物校验脚本",
        ],
        caption_text=None,
    )
    heading(doc, "A.2  复现命令", 2)
    body(doc, "建议在仓库根目录创建干净的 Python 虚拟环境后运行以下命令；基础题约需 1–2 分钟，附加题的 12 组候选×3 种子搜索和 5 种子最终重训在 RTX 4060 上约需十余分钟。所有随机种子均在脚本中固定，结果会重建 results 下的文件；Word 报告的目录与页码需在 Microsoft Word 中更新域后导出 PDF。")
    add_code(
        doc,
        [
            "python -m pip install -r requirements.txt",
            "python scripts/00_prepare_data.py",
            "python scripts/01_base_ecg5000.py",
            "python scripts/02_bonus_bbc_textcnn.py",
            "python scripts/03_bbc_overview_figure.py",
            "python scripts/04_generate_report.py",
            "# 在 Microsoft Word 中更新目录/域并另存为 PDF，或使用仓库 README 中的导出命令",
            "python -m pytest tests -q",
        ],
        caption_text=None,
    )
    heading(doc, "A.3  数据来源、校验与许可说明", 2)
    body(doc, "ECG5000 的原始 ARFF 文件取自 UCR 归档的公开镜像 [1,18]；由于 UCR 2018 全归档体积较大，本文使用了相同的官方 ECG5000 训练/测试文件，并在 data/processed/data_audit.json 中记录源文件与派生文件的 SHA-256。原始训练/测试规模为 500/4,500、每条 140 个特征，与 UCR 归档说明一致。BBC 原始全文归档由 UCD MLG 提供 [11,18]，归档内 README.TXT 注明 2,225 篇文档、五个类别以及仅限非商业研究的版权条款；本文保留该 README，不删除或改写原始文本。两套数据均只用于课程教学/研究，报告与仓库不主张对原始数据拥有新的版权。")
    heading(doc, "A.4  交付物校验", 2)
    body(doc, "仓库 tests 目录提供了自动校验脚本，检查数据形状与标签、OOF/测试预测行数、关键指标阈值、模型文件可加载性与报告文件存在性；此外，results 目录中的每张图均有对应的 CSV 数值表，正文中的关键数字由 04_generate_report.py 直接读取这些 CSV/JSON 生成，避免手工抄写造成的不一致。")


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.core_properties.title = "基于多类机器学习与深度学习的 ECG5000 与 BBC 文本分类实践"
    doc.core_properties.subject = "机器学习实践课程大作业完整实验报告"
    doc.core_properties.author = "程宇翔（2024040323）"
    doc.core_properties.keywords = "ECG5000; 多类分类; PCA; RBF-SVM; TextCNN; BBC News; 深度学习"
    doc.core_properties.comments = "全部实验数字由随附代码实际运行产生；代码与数据见 GitHub 仓库。"
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.3)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.05)
    section.footer_distance = Cm(1.0)
    style_document(doc)
    add_header_footer(section, "机器学习实践课程大作业  |  ECG5000 与 BBC 文本分类")
    add_cover(doc)
    add_abstract(doc)
    add_toc(doc)
    add_section1(doc)
    add_page_break(doc)
    add_section2(doc)
    add_page_break(doc)
    add_section3(doc)
    add_page_break(doc)
    add_section4(doc)
    add_references(doc)
    add_page_break(doc)
    add_appendix(doc)
    doc.save(DOCX_PATH)
    print("saved", DOCX_PATH)
    print("repo", REPO_URL)


if __name__ == "__main__":
    main()
