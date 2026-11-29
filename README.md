# L2M3 ACS–CSD 子集统计与实体消歧检查

本子集来自 L2M3 Figshare 第 3 版。按不区分大小写的 CSD Refcode，将 ACS 合成表的 11,054 个有效编号与结构包的 31,232 个 CIF 文件名匹配，得到 **8,790 条合成记录、8,790 个不同 Refcode 和 2,976 个不同 DOI**。这是两个官方文件的交集。[L2M3 Figshare 第 3 版](https://doi.org/10.6084/m9.figshare.27187917.v3)

- [合成表 CSV](./ACS_CSD_8790.csv) 保留发布表中的字段，并添加 DOI 和相对 CIF 路径。
- [合成记录 JSONL](./ACS_CSD_8790.jsonl) 保留原发布 JSON 中的材料信息、实验步骤、用量及属性。
- [CIF 目录](./cif/) 存放 8,790 个匹配结构。全部 CIF 的空间群编号字段为 `1`（P1）。此次检查读取了 CIF 标注，未逐结构重新计算几何或筛查无序。
- [官方原文件](./source/) 含 ACS CSV、ACS JSON 和完整结构包，三份文件均通过发布方 MD5 校验。[完整统计 JSON](./statistics.json)

## 字段覆盖率

覆盖率按 8,790 条记录计算。空值、空列表和空对象计为缺失，名称频次按列表中的出现次数计算，统计前只去掉名称首尾空格。

| 字段 | 有值记录数 | 占比 |
|---|---:|---:|
| 化学式 | 8,755 | 99.6% |
| 前驱体列表 | 8,651 | 98.4% |
| 溶剂 | 8,259 | 94.0% |
| 合成方法 | 8,551 | 97.3% |
| 温度 | 6,791 | 77.3% |
| 时间 | 7,844 | 89.2% |
| 压力 | 1,151 | 13.1% |
| 密度 | 8,790 | 100% |

最常见的原标签为 `chemical synthesis`（4,907 条）、`solvothermal synthesis`（3,426 条）及 `hydrothermal synthesis`（157 条）。另有 7 条写成 `solvothermal_synthesis`。前驱体列表含 23,021 次名称出现、5,542 种字符串，溶剂列表含 12,220 次名称出现、919 种字符串。

## 实体消歧

| 对象 | 检查结果 |
|---|---|
| MOF 结构 | 全部记录已对齐到 CSD Refcode，JSON 中的化学式来源均标为 `csd`，其中 286 条带材料同义名。此次按 Refcode 匹配，未验证不同 Refcode 之间是否存在等价结构。 |
| 溶剂 | 原始合成表中 `H2O`（1,708 次）、`water`（1,620 次）、`distilled water`（545 次）仍分别出现。作者的推荐器另有溶剂同义词表。直接按整个名称匹配词表，可覆盖 205/919 种写法、10,446/12,220 次出现。该口径没有拆分混合溶剂。 |
| 金属前驱体 | 六水硝酸锌仍分别写成 `Zn(NO3)2⋅6H2O`（427 次）、`zinc nitrate hexahydrate`（8 次）及 `Zinc nitrate hexahydrate`（9 次）。 |
| 配体 | 对苯二甲酸仍分别写成 `H2BDC`（24 次）、`H2bdc`（35 次）及 `terephthalic acid`（22 次）。论文内代号 `L` 出现在 94 个不同 DOI 的 327 条记录中。 |

合成步骤的原料对象保存名称、用量、单位、浓度等字段。检查整个发布子集的 JSON 键后，未发现用于归并溶剂、金属前驱体或配体名称的 PubChem CID、InChIKey 或 SMILES 字段。[结构清洗方法](https://arxiv.org/pdf/2404.13053#page=17) · [推荐器溶剂归并代码](../L2M3-master/experimental/synthesis_recommender/generate_dataset.ipynb#L565) · [推荐器前驱体处理代码](../L2M3-master/experimental/synthesis_recommender/generate_dataset.ipynb#L615)
