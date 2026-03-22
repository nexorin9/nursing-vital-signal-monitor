# 护理预警哨兵 (Nursing Vital Signal Monitor)

实时分析护理记录中的生命体征时序数据，预测患者 24 小时内病情恶化风险，生成 AI 护理观察建议，帮助护士提前发现问题。

## 核心功能

1. **护理记录时序分析** - 将护理记录按患者 ID 组织为时序，支持滑动窗口统计
2. **多指标异常检测规则引擎** - 配置化的告警规则（阈值、持续时间、变化率）
3. **轻量级 ML 异常检测** - IsolationForest + Z-score 补充规则引擎
4. **LLM 生成第一人称 AI 护士观察日志** - 智能生成护理建议
5. **CLI 报告界面** - 支持文本/Markdown/HTML 多种格式输出

## 技术栈

- Python 3.10+
- pandas - 数据处理
- scipy, scikit-learn - 统计分析
- matplotlib - 可视化
- openai / anthropic - LLM API 集成

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 准备数据

将护理记录数据整理为 CSV 格式，参考 `data/nursing_records_sample.csv` 的字段结构。

### 运行分析

```bash
# 单患者分析
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md

# 批量分析
python -m src.main --input data/nursing_records_sample.csv --batch --format html

# 自定义规则
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --rules-config config/alert_rules.yaml
```

## CLI 详细使用示例

### 单患者分析

```bash
# 文本格式输出到控制台
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format text

# Markdown 格式输出到文件
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md --output reports/P001_report.md

# HTML 格式报告（自动在报告中包含可视化图表）
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format html --output reports/P001_report.html

# 显示风险最高的 3 个患者
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --top-n 3

# 不使用 LLM（仅规则引擎 + 异常检测，适合无 API 环境）
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --no-llm

# 强制使用模板生成（当 LLM API 不可用时降级）
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --no-llm-fallback
```

### 批量分析

```bash
# 批量分析所有患者，输出汇总报告
python -m src.main --input data/nursing_records_sample.csv --batch --format md --output reports/batch_report.md

# 批量分析并导出为 HTML（包含所有患者图表）
python -m src.main --input data/nursing_records_sample.csv --batch --format html --output reports/batch_report.html

# 生成汇总报告（显示所有患者风险等级排序）
python -m src.main --input data/nursing_records_sample.csv --batch --summary-output reports/summary.txt

# 显示风险最高的 5 个患者
python -m src.main --input data/nursing_records_sample.csv --batch --top-n 5 --output reports/top5_risks.md
```

### 自定义规则

```bash
# 使用自定义告警规则文件
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --rules-config config/alert_rules.yaml

# 批量分析时使用自定义规则
python -m src.main --input data/nursing_records_sample.csv --batch --rules-config config/alert_rules.yaml
```

### 日志与调试

```bash
# 显示详细日志
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --verbose

# 静默模式（不显示日志）
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --quiet

# 输出日志到文件
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --log-file logs/analysis.log
```

### 数据导出

```bash
# 导出告警数据为 CSV
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --export-alerts reports/alerts.csv

# 导出告警数据为 Excel
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --export-alerts reports/alerts.xlsx

# 导出完整分析结果为 JSON
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --export-json reports/P001_full.json

# 批量导出所有患者告警
python -m src.main --input data/nursing_records_sample.csv --batch --export-alerts reports/all_alerts.csv
```

### 输出示例

**文本格式报告片段：**

```
=== 患者 P001 护理预警分析报告 ===
住院天数: 5 天
风险等级: 中

【最新生命体征】
- 体温: 37.8°C (正常)
- 脉搏: 88 次/分 (正常)
- 呼吸: 20 次/分 (正常)
- 血压: 128/82 mmHg (正常)

【活跃告警】
[⚠️ 中] 体温偏高: 37.8°C 超过阈值 37.5°C
[⚠️ 低] 脉搏偏快: 88 次/分 超过阈值 85 次/分

【AI 护士观察日志】
患者体温呈上升趋势，建议加强体温监测。当前脉搏偏快，
需关注是否存在感染或脱水倾向。建议记录出入量变化。
```

**Markdown 格式报告片段：**

```markdown
# 患者 P001 护理预警分析报告

## 患者概览
| 项目 | 数值 |
|------|------|
| 住院天数 | 5 天 |
| 风险等级 | 中 |
| 告警次数 | 2 |

## 生命体征趋势
![体温曲线](vital_signs.png)

## AI 护士观察日志
患者体温呈上升趋势，建议加强体温监测...
```

## 项目结构

```
nursing-vital-signal-monitor/
├── README.md
├── requirements.txt
├── .gitignore
├── buymeacoffee.png
├── config/
│   ├── alert_rules.yaml
│   └── llm_config.yaml
├── data/
│   └── nursing_records_sample.csv
├── src/
│   ├── main.py
│   ├── data_loader.py
│   ├── time_series_analyzer.py
│   ├── alert_engine.py
│   ├── anomaly_detector.py
│   ├── nursing_narrator.py
│   ├── report_generator.py
│   └── ...
└── tests/
```

## 告警规则

系统预置以下默认告警规则：

| 规则 | 条件 |
|------|------|
| 体温过高 | 体温 > 38.5°C 持续 2h |
| 脉搏过速 | 脉搏 > 120 次/分 持续 1h |
| 血压异常 | 舒张压 > 100 或 < 60 mmHg |
| 出入量失衡 | 负平衡 > 1000ml/24h |
| 血压骤降 | 收缩压下降 > 20 mmHg |

## 配置

LLM API 密钥配置在 `.env` 文件中：

```bash
cp .env.example .env
# 编辑 .env 填入您的 API 密钥
```

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAUqvbWW92zabJdCmN3CSwpsVM6sd` |
