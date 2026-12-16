# 参考文献与资料来源

- 整理日期：2026-12-15
- 维护人：成员 B
- 用途：第 1 天需求与设计、后续报告 B 章节、PPT 方法页和答辩依据

本清单共 19 条，优先采用数据发布机构、原始论文、作者专著和软件官方文档。编号与需求文档、报告和 PPT 中的引用保持一致。题录整理日期为 2026-12-15；当前执行环境无法连接外部网站，本次未逐链联网核验，链接采用出版方页面、DOI 或机构官方入口，正式提交前可在有网络时点开复查。项目实际使用的数据版本、许可和统计数字以本地 `evidence/` 与 `docs/data_source.md` 为准。

## 一、数据来源与许可

**[1]** Patel, R. (2026). *Crop Yield Prediction Dataset* (Version 7) [Data set]. Kaggle. https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset

用途：项目唯一数据快照。Kaggle 元数据记录创建者为 Rishi Patel、版本为 Version 7、最近更新为 2026-05-18，数据卡声明农作物产量与农药数据来自 FAO、降雨与平均气温来自 World Bank。引用数据集时应保留版本号。

**[2]** Food and Agriculture Organization of the United Nations. (n.d.). *FAOSTAT* [Data portal]. https://www.fao.org/faostat/en/

用途：Kaggle 数据卡声明的农作物产量和农药数据上游机构。FAOSTAT 提供粮食与农业统计的官方口径、指标定义和国别数据；报告说明上游来源时引用，不把它写成项目的直接下载入口。

**[3]** World Bank. (n.d.). *World Bank Open Data* [Data portal]. https://data.worldbank.org/

用途：Kaggle 数据卡声明的降雨与平均气温上游机构。Kaggle 页面把许可标为 World Bank Dataset Terms of Use；使用时应遵守上游条款，不重新发布原始数据作为项目自有数据。实际许可记录见 `docs/data_source.md` 与 `evidence/kaggle_public_metadata.json`。

## 二、聚类与国家画像方法

**[4]** Thorndike, R. L. (1953). Who belongs in the family? *Psychometrika, 18*(4), 267–276. https://doi.org/10.1007/BF02289263

用途：组内平方和随类别数增加而下降、用“肘部”辅助选择类别数的经典来源。项目用它解释肘部法的思想，并同时报告轮廓系数，避免只凭图形主观选 K。

**[5]** MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. In L. M. Le Cam & J. Neyman (Eds.), *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 281–297). University of California Press.

用途：K-Means 名称与基本思想的经典文献。项目用其说明通过迭代把样本分到最近的簇中心并更新中心。

**[6]** Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489

用途：K-Means 常用的最小二乘/交替优化表述。报告方法部分用它支撑“固定 K、初始化中心、分配样本、更新中心直到收敛”的算法说明。

**[7]** Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

用途：轮廓系数原始文献。项目对 K=2 至 6 的 K-Means 结果计算轮廓系数，用其衡量类内紧密度和类间分离度。

**[8]** Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer. https://doi.org/10.1007/b98835

用途：主成分分析的权威专著。项目用 PCA 把标准化后的国家画像投影到低维平面展示群体结构；PCA 只用于可视化，聚类仍在约定的标准化特征空间进行。

## 三、关联规则与模式评估方法

**[9]** Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. In J. B. Bocca, M. Jarke, & C. Zaniolo (Eds.), *Proceedings of the 20th International Conference on Very Large Data Bases* (pp. 487–499). Morgan Kaufmann. https://www.vldb.org/conf/1994/P487.PDF

用途：Apriori 与关联规则挖掘的经典文献，给出频繁项集、支持度、置信度及先验剪枝思想。若项目使用 Apriori，方法部分引用此文。

**[10]** Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. *ACM SIGMOD Record, 29*(2), 1–12. https://doi.org/10.1145/335191.335372

用途：FP-Growth/FP-Tree 原始文献。若项目选择 FP-Growth 以避免候选集生成，应引用此文说明频繁模式树与条件模式基。

**[11]** Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

用途：随机森林原始文献，用于报告中对成员 A 分类候选模型的基本说明。成员 B 不据此改写 A 的模型结果。

**[12]** Han, J., Kamber, M., & Pei, J. (2012). *Data Mining: Concepts and Techniques* (3rd ed.). Morgan Kaufmann.

用途：数据挖掘教材，用于统一模式挖掘、聚类、离群分析、评估指标和结果解释的术语。报告 B 章节的方法框架可参考其“数据—模式—评估—知识”的思路。

**[13]** Witten, I. H., Frank, E., Hall, M. A., & Pal, C. J. (2016). *Data Mining: Practical Machine Learning Tools and Techniques* (4th ed.). Morgan Kaufmann.

用途：Weka 的经典配套教材，说明 Weka 的数据格式、关联规则评估和机器学习实验流程。用于第 6 天 Weka 关联规则复核及差异解释。

## 四、软件与可复现工具

**[14]** Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

用途：scikit-learn 软件论文。项目用它实现标准化、K-Means、PCA、轮廓系数及分类流水线，并在报告中说明软件来源。

**[15]** McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

用途：pandas 的软件论文。项目用 pandas 读取 CSV、分组聚合、连接冻结资产和整理输出表。

**[16]** Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., Gérard-Marchant, P., Sheppard, K., Reddy, T., Weckesser, W., Abbasi, H., Gohlke, C., & Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2

用途：NumPy 软件论文。项目用其完成数值计算、数组运算和随机过程设置。

**[17]** Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

用途：Matplotlib 软件论文。项目用其输出可复现的 EDA、聚类、规则图和报告图件。

**[18]** Streamlit. (n.d.). *Streamlit Documentation* [Software documentation]. https://docs.streamlit.io/

用途：Streamlit 官方文档。成员 B 按文档实现单页表单、输入控件、状态展示、缓存和运行命令，系统使用说明与答辩操作以其为准。

**[19]** University of Waikato. (n.d.). *Weka: Machine Learning Software* [Software and documentation]. https://www.cs.waikato.ac.nz/ml/weka/

用途：Weka 官方软件、数据格式和文档入口。第 6 天用 Weka 的关联规则功能复核 B 的离散训练事务，并记录软件版本、参数和与 Python 的差异。

## 引用与章节对应建议

| 报告或 PPT 内容 | 建议引用 |
|---|---|
| 数据来源、版本、许可与上游机构 | [1]–[3] |
| 肘部法、K-Means、轮廓系数、PCA | [4]–[8] |
| Apriori、FP-Growth、模式评估术语 | [9]、[10]、[12] |
| 成员 A 的随机森林候选模型 | [11] |
| Weka 规则复核 | [13]、[19] |
| Python 分析流水线、图表和 Streamlit 应用 | [14]–[18] |
