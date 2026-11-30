# IM 股指期货技术指标量化研究系统

面向中证 1000 股指期货的离线研究工程，覆盖分合约数据审计、多周期指标、收益标签、单指标检验、市场状态与增量比较、三类策略走步回放和收盘监控。

## 安装和测试

需要 Python 3.11 或以上版本。以下 PowerShell 命令在本仓库根目录执行。

```powershell
python -m pip install .
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m unittest discover -s tests -q
```

行情由本地数据目录提供。安装后的命令统一接受 `--data-root`，所需文件与时区口径见开发说明。研究输出写入独立运行目录，使用原始输入指纹和配置记录来源。

- [V1.0 开发交付规格书](docs/SPEC_V1.0.md)
- [命令、数据字典、指标口径和验收](docs/IM_INDICATOR_RESEARCH.md)
