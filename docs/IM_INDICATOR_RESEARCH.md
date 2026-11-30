# IM 分合约技术指标研究

本模块执行《IM 股指期货技术指标量化研究系统开发交付规格书 V1.0》的首批工程工作。数据输入为工作区已有的分合约 CSV、中证 1000 指数分钟线、中金所交易日历、合约元数据与独立日线。配置文件记录各源的相对路径。公共行情以只读方式打开，运行目录保存所用文件的 SHA-256 和代码、依赖、参数版本。更新行情后可根据指纹判断两轮输入有无变化。精确重放需要保留相同版本的源文件。

## 运行与查询

在本项目目录使用 Python 3.11 或以上版本。源代码运行与已安装命令使用同一入口。输出目录须为新路径。

```powershell
python -m pip install .
im-indicators --config configs/indicator_research.json --data-root ../数据 --start 2026-08-24 --end 2026-09-30 --out runs/replay
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m unittest discover -s tests -q
```

也可设置上述 PYTHONPATH 后用 `python -m intraday_lab.indicator_run` 执行相同参数。日期区间为闭区间，第一天起才积累指标历史。研究某个窗口时，应把运行开始日提前，使目标样本具备所需的预热长度。

## 本地分钟行情复核

截至 2026-11-30，`数据/期货/股指期货` 有 54 份 IM 分合约分钟文件，共 506,822 行。近月拼接文件从 2022-07-22 起覆盖中金所日历全部 1,056 个开市日，每天 240 条且无重复。同合约分钟汇总与独立日线一致且采用分钟起点口径的有 995 天。另有 23 天采用终点网格且日线 OHLCV 有差异，38 天超出了本次可配对的独立日线日期范围。

原有成交量主力规则在 1,056 天中得到 1,018 天的映射，其中 853 天有完整起点网格、价格和数量通过检查且与独立日线一致。2026-08-24 的 IM2609 有 240 条终点标记分钟线，成交量合计 154,584 手，独立日线记录 174,420 手。2026-09-18 至 09-30 的其余八个缺口均为 IM2612，当天近月拼接记录 IM2609 或 IM2610。这八天的近月分钟均可与各自的日线对上。2026-10-09 起，用于映射的全合约独立日线已超出快照范围。

将指标运行窗口扩至 2026-08-03 至 2026-11-30 后，五分钟相对成交量有 1,584 条非空结果，覆盖 IM2610、IM2611 和 IM2612。该结果按合约计算，可用性与成交量主力映射分开核对。中证 1000 现货分钟文件从 2026-04-17 起有记录，138 个有记录的交易日中 137 个通过整日分钟网格检查。

```powershell
python -B -m intraday_lab.indicator_run --config configs/indicator_research.json --start 2026-08-03 --end 2026-11-30 --out runs/indicator_extended
python -B audit/check_im_minute_coverage.py --out runs/coverage
```

留档见 逐日行情覆盖（运行输出）、分合约会话检查（运行输出） 和 扩窗指标数据库（运行输出）。

## 指标查询示例

```sql
SELECT contract, bar_end, close, atr, adx, basis, core_ready
FROM features_5m
WHERE contract = 'IM2609' AND date = '2026-09-01 00:00:00+08:00'
ORDER BY bar_end;
```

## Phase 3 单指标样本外研究

在项目目录运行以下命令。实验配置固定指标、周期、预测期限、时间切分和成本情景。研究仅纳入独立日线 OHLCV 一致的完整主力日。指标预热可使用同合约此前通过同样质量检查的交易日。训练、验证和测试之间各保留一个隔离交易日。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m intraday_lab.indicator_study --out runs/indicator_study_replay
```

`study.sqlite` 存储研究用特征和标签。诊断标签采用同交易时段内的收盘到收盘对数收益。执行情景从信号后一分钟的分钟开盘价入场，于设定持有时间后的分钟收盘价退出。入场和退出分钟需要有成交量，持有路径用分钟高低点计算多空 MFE 与 MAE。窗口越过交易时段时留空。

运行保留逐日准入、训练分位阈值、日级 IC、按阶段汇总的假设检验、分位与执行成本、测试分层和输入指纹。HAC 和循环分块 Bootstrap 使用各组合中实际有 IC 的交易日，日内重叠观测先汇总到交易日。各组合参与 FDR 校正；样本不足保留空值。分层结果用于描述，本次 FDR 针对最终测试的预定义全样本组合。

## Phase 4 市场状态与增量信息

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m intraday_lab.indicator_incremental --phase3 runs/im_single_indicator_20261130 --out runs/indicator_incremental_replay
```

基准模型使用过去 5 分钟和 15 分钟的已实现收益，以及上海时间的日内决策槽位。用同合约、同日且在决策时点到期的标签作为历史收益控制。缺少这两项历史收益的开盘时点停止进入配对比较。加入单项指标、加入全组和逐组移除均在各自相同的完整行上比较，对缺少任何组指标的行不会填补。相对成交量和基差只参加单项比较。执行情景收益为主要目标，原始收盘收益用于口径对照。

两个模型的样本外 R² 使用同一训练均值为基准。模型的正 ΔR² 表示预测平方误差相对减少，日均损失差的正值表示日期等权后仍有改善。验证与测试均须满足这两项方向条件，且最终测试的 FDR q 值达到门槛。模型复用 Phase 3 已检查过的测试窗口，结论适用于本次回顾性比较。

## Phase 5 策略原型离线回放

```powershell
python -B -m intraday_lab.indicator_prototypes --phase3 runs/im_single_indicator_20261130 --phase4 runs/im_incremental_20261130 --out runs/im_walk_forward_replay
```

趋势突破、趋势回调和震荡反转共用分钟撮合。每折使用前 360 个准入日估计 ADX、同时间槽相对成交量和 NATR 阈值，留出一个隔离日后验证。信号后一分钟提交模拟订单，以已完成的高周期 K 线筛选。午休前和收盘前安排平仓，止损先于同一分钟结束后才确认的退出规则。逐笔记录信号、下单、成交时间，按实际成交合约核算平今费、滑点和冲击。

每档成本单独跑完各折。费用表沿用既有研究配置，实际账户费率与盘口成交条件另行验证。原型按日内持仓设计，换月时新旧合约的交易独立成交和计费。报告保留权益、逐笔、逐成交、订单事件和按月、年、方向、市场状态的分解。四折回放报告（运行输出）

在 Windows PowerShell 运行图表脚本可复现指标 IC、分位收益、策略净损益和回撤图。

```powershell
.\audit\plot_im_research.ps1 -Phase3 runs/im_single_indicator_20261130 -Phase5 runs/im_walk_forward_20261130 -OutDir runs/im_figures_replay
```

## Phase 6 收盘监控

```powershell
python -B -m intraday_lab.indicator_monitor --phase4-manifest runs/im_incremental_20261130/manifest.json --date 2026-11-30 --as-of '2026-11-30 20:40:00+08:00' --exchange-daily ../work/backfill_20261127/cffex_xml_27.dat ../work/backfill_20261130/cffex_xml_30.dat --out runs/im_monitor_replay
```

收盘监控输出 `status.json`、各周期最后一根已完成 K 线的指标与状态、逐日数据检查和有效主力映射。五分钟和十五分钟状态使用 Phase 4 已冻结的阈值。缺行情或参考数据时会记录告警并返回退出码 2。非交易日和未收盘状态也会给出明确状态。加入 `--refresh` 可在当前上海交易日先运行工作区已有的行情更新器，再做质量核对。

旧日线快照覆盖不足时，可以提供前一交易日和当日的原始中金所日行情 XML。先用前一交易日全品种归档中的 IM 成交量及已核证的合约资格选主力，再用当日档案比对分钟聚合的 OHLCV。归档路径、SHA-256、候选得分和当日核对值写入状态回执。最新样本的补充核证用于收盘监控，历史走步运行仍使用原来的数据快照。

## 数据字典与时间口径

| 数据或字段 | 定义 |
| --- | --- |
| features_1m、5m、15m、30m、60m（表名前缀均为 features_） | 主键为具体合约和 bar_end。date 为上海交易日零点，bar_end 为含时区的完成时间，OHLC 为原合约点数，volume 为手数。原始 CSV 的 datetime 采用分钟起点口径。 |
| bucket、segment | bucket 从开盘起按交易分钟编号。上午、下午各 120 分钟。缺分钟时仅生成缺口前的完整 bar。相邻合约切换、缺失交易日或时间桶出现缺口时重启滚动计算。 |
| turnover、open_interest | 成交额取完整分钟之和，持仓量取最后一分钟 close_oi 的原始快照。缺字段返回 NULL。 |
| spot_close、if_close | 同一完成时刻的中证 1000 指数收盘价、同交割月 IF 收盘价。缺少对照 bar 时返回 NULL。 |
| data_quality_report.csv | 每合约每日一行，记录缺失、重复、错时、非法价格或数量、零量、首个异常示例、可生成的分钟数以及日线比对结果。issues 为日终审计结果。 |
| dominant_contract_map.csv | 在上一交易日已上市、当前交易日尚可交易的 IM 合约中按上一日成交量选主力，可改用持仓量；并列取代码最小者。候选合约的日线记录缺失时映射留空。minute_rows_available 显示选中合约当天实际可用分钟数。 |
| rolls.csv | 记录连续有效映射间发生的切换、旧新代码、上一交易日两份合约收盘价之差（新减旧）。 |
| aligned_5m | 同合约、同日按 backward as-of 对齐 15、30、60 分钟特征，保留各自完成时间。某周期当天第一根 bar 完成前为空。 |

时间戳口径仅获网格与日线聚合支持的样本用于工程诊断。日终发现 OHLCV 差异时，质量报告标记错误。工程表保留当时可计算的前缀，正式研究须按质量报告另行准入。交易日内第一次缺失、重复或非法分钟起停止输出，零成交的真实 bar 保留。当前未逐分钟核证供应商标签与 OI 定义，未验证的费用、历史广度及订单流需独立数据支持。

## 指标计算

| 特征 | 定义与预热 |
| --- | --- |
| EMA、MACD | EMA 从首个有效价递推，系数 2/(n+1)，至少 n 根才输出。DIF 为快慢 EMA 差，DEA 为 DIF 的 EMA，柱值为 DIF−DEA。 |
| TR、ATR、NATR | TR 取高低差与相对前收盘两种绝对价差的最大值。Wilder 从首 n 个有效值的算术平均开始，随后按 1/n 递推。NATR 为 100×ATR/收盘价。 |
| DI、ADX | 正负方向变动每根只保留较大且为正的一侧，相等记零。分别取 Wilder 平滑并除以同期平滑 TR 后乘 100。ADX 平滑 100×两 DI 之差的绝对值/两 DI 之和；无方向时 DX 为零。 |
| RSI、ROC、CCI | RSI 为 100×平滑涨幅/(平滑涨幅+平滑跌幅)，横盘记 50。ROC 为当期与 k 根前收盘之比减一。CCI 用典型价偏离滚动均值除以 0.015 倍窗口平均绝对偏差。 |
| 布林带、Donchian | 布林带取滚动均值加减配置倍数的总体标准差。带宽按中轨标准化，%B 按上下轨归一，带宽分位数取尾随窗口排名。Donchian 排除当前 bar。 |
| VWAP、相对量 | 日内从 1 分钟典型价×量累计计算 VWAP，各周期取结束时的值。相对量分母分别为此前 20 个交易日、同合约同时间槽的均值和中位数。 |
| 成交量分布 | 每分钟成交量归入典型价最近的一档。POC 取最大量价位，并列取低价。价值区从 POC 向相邻有成交的价位逐档扩展，优先较大量，并列扩低价，覆盖累计量的 70% 后取 VAH、VAL。此为分钟近似。 |
| 期货特征 | OI 变化取 k 根差分与相对变化，价格及 OI 方向各取变化符号。basis 为期货减现货，relative_basis 为期现比减一。年化采用自然日 365/距到期日天数，交割日置空。RS 为 IM 与同月 IF 一根 bar 简单收益之差。 |

各特征的 NULL 表示预热不足、缺输入或分母无定义。core_ready 表示两条均线中的慢线、MACD 柱、ADX、RSI、ATR、布林中轨与 CCI 均有值；RVOL、基差和相对强弱需独立检查对应列。指标均在 bar_end 可用。
