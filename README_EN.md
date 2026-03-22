# Nursing Vital Signal Monitor

Real-time analysis of vital sign time-series data from nursing records, predicting patient deterioration risk within 24 hours, generating AI nursing observation recommendations to help nurses identify issues early.

## Core Features

1. **Nursing Record Time-Series Analysis** - Organizes nursing records by patient ID into time-series data, supporting sliding window statistics
2. **Multi-Indicator Anomaly Detection Rule Engine** - Configurable alert rules (thresholds, duration, rate of change)
3. **Lightweight ML Anomaly Detection** - IsolationForest + Z-score to supplement the rule engine
4. **LLM-Generated First-Person AI Nurse Observation Logs** - Intelligently generates nursing recommendations
5. **CLI Report Interface** - Supports multiple output formats: text/Markdown/HTML

## Tech Stack

- Python 3.10+
- pandas - Data processing
- scipy, scikit-learn - Statistical analysis
- matplotlib - Visualization
- openai / anthropic - LLM API integration

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Prepare Data

Organize nursing record data into CSV format, refer to the field structure in `data/nursing_records_sample.csv`.

### Run Analysis

```bash
# Single patient analysis
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md

# Batch analysis
python -m src.main --input data/nursing_records_sample.csv --batch --format html

# Custom rules
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --rules-config config/alert_rules.yaml
```

## CLI Detailed Usage Examples

### Single Patient Analysis

```bash
# Text format output to console
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format text

# Markdown format output to file
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md --output reports/P001_report.md

# HTML format report (automatically includes visualizations in report)
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format html --output reports/P001_report.html

# Display top 3 highest risk patients
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --top-n 3

# Without LLM (rule engine + anomaly detection only, for environments without API)
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --no-llm

# Force template generation (fallback when LLM API is unavailable)
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --no-llm-fallback
```

### Batch Analysis

```bash
# Batch analyze all patients, output summary report
python -m src.main --input data/nursing_records_sample.csv --batch --format md --output reports/batch_report.md

# Batch analyze and export as HTML (includes all patient charts)
python -m src.main --input data/nursing_records_sample.csv --batch --format html --output reports/batch_report.html

# Generate summary report (shows risk level ranking for all patients)
python -m src.main --input data/nursing_records_sample.csv --batch --summary-output reports/summary.txt

# Display top 5 highest risk patients
python -m src.main --input data/nursing_records_sample.csv --batch --top-n 5 --output reports/top5_risks.md
```

### Custom Rules

```bash
# Use custom alert rules file
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --rules-config config/alert_rules.yaml

# Use custom rules for batch analysis
python -m src.main --input data/nursing_records_sample.csv --batch --rules-config config/alert_rules.yaml
```

### Logging and Debugging

```bash
# Show detailed logs
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --verbose

# Quiet mode (suppress logs)
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --quiet

# Output logs to file
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --log-file logs/analysis.log
```

### Data Export

```bash
# Export alert data as CSV
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --export-alerts reports/alerts.csv

# Export alert data as Excel
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --export-alerts reports/alerts.xlsx

# Export full analysis results as JSON
python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --export-json reports/P001_full.json

# Batch export all patient alerts
python -m src.main --input data/nursing_records_sample.csv --batch --export-alerts reports/all_alerts.csv
```

### Output Examples

**Text Format Report Snippet:**

```
=== Patient P001 Nursing Alert Analysis Report ===
Hospitalization Days: 5 days
Risk Level: Medium

【Latest Vital Signs】
- Temperature: 37.8°C (Normal)
- Pulse: 88 bpm (Normal)
- Respiration: 20 breaths/min (Normal)
- Blood Pressure: 128/82 mmHg (Normal)

【Active Alerts】
[⚠️ Medium] Elevated Temperature: 37.8°C exceeds threshold 37.5°C
[⚠️ Low] Tachycardia: 88 bpm exceeds threshold 85 bpm

【AI Nurse Observation Log】
Patient temperature shows an upward trend, recommend strengthening temperature monitoring.
Current pulse is elevated, monitor for possible infection or dehydration.
Recommend documenting intake/output changes.
```

**Markdown Format Report Snippet:**

```markdown
# Patient P001 Nursing Alert Analysis Report

## Patient Overview
| Item | Value |
|------|-------|
| Hospitalization Days | 5 days |
| Risk Level | Medium |
| Alert Count | 2 |

## Vital Signs Trend
![Temperature Curve](vital_signs.png)

## AI Nurse Observation Log
Patient temperature shows an upward trend, recommend strengthening temperature monitoring...
```

## Project Structure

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

## Alert Rules

The system comes with the following default alert rules:

| Rule | Condition |
|------|----------|
| High Temperature | Temperature > 38.5°C for 2h |
| Tachycardia | Pulse > 120 bpm for 1h |
| Blood Pressure Abnormality | Diastolic > 100 or < 60 mmHg |
| Intake/Output Imbalance | Negative balance > 1000ml/24h |
| Sudden Blood Pressure Drop | Systolic drop > 20 mmHg |

## Configuration

LLM API key is configured in the `.env` file:

```bash
cp .env.example .env
# Edit .env to enter your API key
```

## License

MIT License
