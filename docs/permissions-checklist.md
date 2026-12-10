# TB 代码与 Wannier 数据授权确认清单

用于 MBLL_solver 公开前向合作者核实授权。盘点基于项目提交 `28b19f7`。项目保持私有，公开许可待定。已有书面许可的条目可直接登记适用版本、条款和范围。

## 先联系 TB 上游维护者

从 `hshiai/hofstadter_tb` 迁入的四个源文件对应下面三个发布文件。上游提交历史包括 `hshiai` 和 `qiaokangk`。可以先请维护者 `hshiai` 核实原实现的权利人，再由论文工作副本的贡献者确认其修改。对照了所用父提交 `70e204d`、论文实际使用的代码快照，以及 2026-12-10 读取的上游默认分支 `565deac`，这些版本均未见项目级许可文件。另行授予的权利可由合作者补充。[所用父提交](https://github.com/hshiai/hofstadter_tb/tree/70e204df7d448c645c8508d1d1834c639eadfbc7) · [论文快照文件校验值](tb_snapshot.json) · [核对的上游版本](https://github.com/hshiai/hofstadter_tb/tree/565deacd5fed684f8db872b3a5e0e3d8d8a26053)

| 发布文件 | 上游文件 | 请确认的具体内容 | 状态 |
|---|---|---|---|
| [model.py](../src/mbll/tb/model.py) | `model.py` | 随包分发改编后的跃迁表示、轨道中心、模型读取和厄米性检查 | 待确认 |
| [wannier90_io.py](../src/mbll/tb/wannier90_io.py) | `wannier90_io.py` | 随包分发原样复制的 Wannier90 格式读取器。此文件与所用快照逐字节相同 | 待确认 |
| [magnetic.py](../src/mbll/tb/magnetic.py) | `hofstadter.py` 和 `band.py` | 随包分发斜晶格 Peierls 相位、磁哈密顿量和零场 Bloch 矩阵。磁场构造器含父提交之后的工作副本修改，需要覆盖这部分改动 | 待确认 |

## 与组内实现者确认的代码

可按贡献人一次确认多项。请对方指出哪些部分由自己或所在单位授权，哪些部分另有贡献者或既有条款。

| 实现 | 本仓库中的文件 | 可追溯的研究代码 |
|---|---|---|
| 通用 Wannier 投影、傅里叶变换、中心和 Wannier90 导出 | [projection.py](../src/mbll/tb/projection.py)、[links.py](../src/mbll/tb/links.py)、[构造入口](../tools/build_wannier.py) | `bloch_LL_oblique/cases/wannier_comparison/{build,wannier_links}.py` 与 `bloch_LL_oblique/src/peierls.py` 的投影函数 |
| AA 和 AB SnSe₂ 的层–自旋试探态、Kramers 对和实空间自旋量 | [kramers_pair.py](../src/mbll/tb/kramers_pair.py) | 从 `cases/snse2_aa/theta_3p89/wannier_orbitals.py` 抽出并参数化，供两种堆垛使用 |
| TBG 对称化十带与两带 clover 的构造 | [构造入口](../cases/tbg/construct.py) 和 [construction 目录](../cases/tbg/construction) | `wannier_comparison/tbg_supplement/{symmetrize,clover,signed_neighbors}.py`、`wannier_comparison/smooth.py` 及接入连续模型的适配代码 |
| 实空间 Peierls 相位核对、各向异性三角 TB 算例 | [相位检验](../tests/test_peierls.py)、[三角 TB 计算](../src/mbll/triangular.py) | `wannier_comparison/check_magnetic_phases.py` 的投影检验，以及 `cases/snse2_ab/theta_3p89/field/anisotropic_triangular.py` 的模型与开轨道计算 |

## 与 Wannier 数据生成者或提供者确认的文件

共八个连续模型、九组 Wannier 数据。请由每组数据的生成者核实来源，并指出有权同意分发的人或单位。文献中的参数出处和随库数值文件的提供者分别记录。

每行包含三个文件。`wannier_tb.dat` 给出晶格、跃迁和轨道位置数据，`orbitals.npz` 给出实空间网格及轨道中心，两组 SnSe₂ 文件含复自旋量，其余七组含分量模值。`model.toml` 是配套 TB 读取与采样描述。三类文件均已与对应研究输入或出图存档逐字节比对。每个文件的原始路径和 SHA-256 见清单。[文件来源与校验值](data_sources.json)

| 数据组 | 轨道数 | 所用版本或子空间 | 分发文件 | 状态 |
|---|---:|---|---|---|
| 方格 | 1 | 最低带 | [跃迁和中心](../cases/square/wannier/wannier_tb.dat) · [轨道网格](../cases/square/wannier/orbitals.npz) · [描述文件](../cases/square/wannier/model.toml) | 待确认 |
| 三角 | 1 | 最低带 | [跃迁和中心](../cases/triangular/wannier/wannier_tb.dat) · [轨道网格](../cases/triangular/wannier/orbitals.npz) · [描述文件](../cases/triangular/wannier/model.toml) | 待确认 |
| 蜂窝 | 2 | 最低两带 | [跃迁和中心](../cases/honeycomb/wannier/wannier_tb.dat) · [轨道网格](../cases/honeycomb/wannier/orbitals.npz) · [描述文件](../cases/honeycomb/wannier/model.toml) | 待确认 |
| Kagome | 3 | 最低三带 | [跃迁和中心](../cases/kagome/wannier/wannier_tb.dat) · [轨道网格](../cases/kagome/wannier/orbitals.npz) · [描述文件](../cases/kagome/wannier/model.toml) | 待确认 |
| 1.05° TBG 十带 | 10 | 对称化十带，中央两带用于和连续模型比较 | [跃迁和中心](../cases/tbg/ten_sym/wannier_tb.dat) · [轨道网格](../cases/tbg/ten_sym/orbitals.npz) · [描述文件](../cases/tbg/ten_sym/model.toml) | 待确认 |
| 1.05° TBG clover | 2 | 局域化 clover，对应同一对中央平带 | [跃迁和中心](../cases/tbg/clover/wannier_tb.dat) · [轨道网格](../cases/tbg/clover/orbitals.npz) · [描述文件](../cases/tbg/clover/model.toml) | 待确认 |
| 3.15° AA-tMoTe₂ | 3 | +K 最高三条价带 | [跃迁和中心](../cases/mote2/wannier/wannier_tb.dat) · [轨道网格](../cases/mote2/wannier/orbitals.npz) · [描述文件](../cases/mote2/wannier/model.toml) | 待确认 |
| 3.89° AA-tSnSe₂ | 2 | M 谷最低 Kramers 对，AA | [跃迁和中心](../cases/snse2_aa/wannier/wannier_tb.dat) · [轨道网格](../cases/snse2_aa/wannier/orbitals.npz) · [描述文件](../cases/snse2_aa/wannier/model.toml) | 待确认 |
| 3.89° AB-tSnSe₂ | 2 | M 谷最低 Kramers 对，AB | [跃迁和中心](../cases/snse2_ab/wannier/wannier_tb.dat) · [轨道网格](../cases/snse2_ab/wannier/orbitals.npz) · [描述文件](../cases/snse2_ab/wannier/model.toml) | 待确认 |

另请基准数据的提供者确认能否随软件分发用于回归测试的 TB 能量摘录。八个 JSON 对应 square、triangular、honeycomb、kagome、tbg、mote2、snse2_aa、snse2_ab，各文件的 `spectra` 中记录对应 TB 原始存档和校验值。半磁通方格和 TBG 的 TB 能隙参照数还写在能隙验证脚本中。WSe₂ 在本项目中使用连续模型和弱场展开，各向异性三角 TB 直接由解析跃迁构造。[基准摘录](../tests/references) · [能隙验证](../tools/validate_gaps.py)

## 每位合作者需要回复什么

- **文件与权利人。** 列出覆盖的行、版本、可授权的个人或单位，以及需要保留的既有许可、署名和论文引用。若某个输入来自第三方，请指出来源及已有授权。
- **项目可以分发什么。** 分别确认能否在 GitHub 公开托管原文件、当前改编版、数值数据及测试摘录，并允许 GitHub 公开仓库的查看和站内 fork。[GitHub 服务条款 D.5](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#5-license-grant-to-other-users)
- **读者可以做什么。** 分别确认下载并运行原版、替换模型输入、发表自己的计算结果、本地修改求解器，以及再分发原版或修改版的范围。代码、跃迁表和轨道图若有不同条件，请分开填写。
- **留存依据。** 记录回复日期、适用文件、具体条件和组内保存的邮件或协议编号。公开文档可仅列最终授权和署名。

可直接转给相应合作者的询问文字如下。

> 我们在整理一个通用的二维周期连续模型 Hofstadter 求解器 MBLL_solver，目前仓库为私有。读者可以用自己的哈密顿量求解磁子带，也可以运行附带的模型和 Wannier 对照算例。我们希望以后在 GitHub 公开当前实现和这些算例。请帮忙确认清单中与你有关的文件、版本及权利人。哪些代码或数据可以公开？读者运行原版、替换模型输入、发表计算结果、本地修改和再分发时分别需要遵守哪些条件？也请给出应保留的署名、文献或既有许可。
