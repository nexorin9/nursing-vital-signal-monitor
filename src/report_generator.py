"""
报告生成器
将分析结果、告警、观察日志汇总生成结构化报告（文本/Markdown/HTML）
"""

import logging
from typing import Optional, Dict, Any, List
from pathlib import Path
from datetime import datetime

from i18n import get_message, get_indicator_label, get_severity_description, get_severity_label, t

logger = logging.getLogger(__name__)


class ReportGenerator:
    """结构化报告生成器"""

    # 严重程度优先级
    SEVERITY_ORDER = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}

    def __init__(self, lang: str = 'zh'):
        """
        Initialize the ReportGenerator.

        Args:
            lang: Language code ('zh' for Chinese, 'en' for English)
        """
        self.report_data: Optional[Dict[str, Any]] = None
        self.lang = lang if lang in ('zh', 'en') else 'zh'

    def build_report_data(
        self,
        patient_id: str,
        patient_data,  # pd.DataFrame
        alerts: List[Dict[str, Any]],
        anomaly_result=None,  # pd.DataFrame from AnomalyDetector
        observation_log: Optional[str] = None,
        overview: Optional[Dict[str, Any]] = None,
        time_range: Optional[tuple] = None,
    ) -> Dict[str, Any]:
        """
        构建报告数据字典（所有格式共用的数据结构）

        Args:
            patient_id: 患者ID
            patient_data: 患者时序数据 DataFrame
            alerts: 告警列表
            anomaly_result: 异常检测结果 DataFrame
            observation_log: AI 观察日志文本
            overview: 患者概览字典（可选）
            time_range: (start_time, end_time) 元组

        Returns:
            报告数据字典
        """
        import pandas as pd

        latest = patient_data.iloc[-1] if len(patient_data) > 0 else None

        # 提取时间范围
        if time_range is None and latest is not None and 'timestamp' in patient_data.columns:
            start_time = patient_data['timestamp'].min()
            end_time = patient_data['timestamp'].max()
            time_range = (start_time, end_time)

        # 生命体征统计
        vital_stats = {}
        vital_cols = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']
        for col in vital_cols:
            if col in patient_data.columns:
                series = patient_data[col].dropna()
                if len(series) > 0:
                    vital_stats[col] = {
                        'latest': float(series.iloc[-1]) if len(series) > 0 else None,
                        'min': float(series.min()),
                        'max': float(series.max()),
                        'mean': float(series.mean()),
                    }

        # 告警摘要
        alert_summary = self._summarize_alerts(alerts)

        # 异常指标
        abnormal_indicators = []
        if anomaly_result is not None and isinstance(anomaly_result, pd.DataFrame):
            if 'is_combined_anomaly' in anomaly_result.columns:
                anomaly_rows = anomaly_result[anomaly_result['is_combined_anomaly'] == True]
                for col in vital_cols:
                    zscore_col = f'zscore_{col}'
                    if zscore_col in anomaly_result.columns:
                        abnormal_count = anomaly_result.loc[
                            anomaly_result['is_combined_anomaly'] == True,
                            zscore_col
                        ].notna().sum()
                        if abnormal_count > 0:
                            abnormal_indicators.append({
                                'indicator': col,
                                'count': int(abnormal_count)
                            })

        self.report_data = {
            'patient_id': patient_id,
            'generated_at': datetime.now(),
            'time_range': time_range,
            'vital_stats': vital_stats,
            'alert_summary': alert_summary,
            'alerts': alerts,
            'abnormal_indicators': abnormal_indicators,
            'observation_log': observation_log,
            'overview': overview or {},
            'record_count': len(patient_data),
        }

        return self.report_data

    def _summarize_alerts(self, alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成告警摘要"""
        if not alerts:
            return {
                'total': 0,
                'by_severity': {},
                'by_rule': {},
                'critical_list': [],
                'high_list': [],
            }

        by_severity: Dict[str, int] = {}
        by_rule: Dict[str, int] = {}
        critical_list: List[Dict[str, Any]] = []
        high_list: List[Dict[str, Any]] = []

        for alert in alerts:
            severity = alert.get('severity', 'medium')
            rule_name = alert.get('rule_name', '未知')

            by_severity[severity] = by_severity.get(severity, 0) + 1
            by_rule[rule_name] = by_rule.get(rule_name, 0) + 1

            if severity == 'critical':
                critical_list.append(alert)
            elif severity == 'high':
                high_list.append(alert)

        # 按优先级排序
        critical_list.sort(key=lambda x: x.get('triggered_at', ''))
        high_list.sort(key=lambda x: x.get('triggered_at', ''))

        return {
            'total': len(alerts),
            'by_severity': by_severity,
            'by_rule': by_rule,
            'critical_list': critical_list[:10],
            'high_list': high_list[:10],
        }

    def generate_text_report(self, data: Optional[Dict[str, Any]] = None, lang: Optional[str] = None) -> str:
        """
        生成纯文本报告

        Args:
            data: 报告数据，若为 None 则使用上次 build 的数据
            lang: Language code override ('zh' or 'en'), uses instance lang if None

        Returns:
            纯文本格式报告
        """
        report_data = data or self.report_data
        if report_data is None:
            return get_message("error_no_report_data", lang or self.lang)

        lang = lang or self.lang
        na = get_message("not_available", lang)

        lines = []
        lines.append("=" * 70)
        lines.append(f"  {get_message('report_title', lang)}")
        lines.append("=" * 70)
        lines.append(f"{get_message('patient_id', lang)}: {report_data['patient_id']}")
        lines.append(f"{get_message('generated_at', lang)}: {report_data['generated_at'].strftime('%Y-%m-%d %H:%M:%S')}")

        # 时间范围
        tr = report_data.get('time_range')
        if tr and tr[0] and tr[1]:
            lines.append(f"{get_message('data_time_range', lang)}: {tr[0].strftime('%Y-%m-%d %H:%M')} ~ {tr[1].strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"{get_message('record_count', lang)}: {report_data.get('record_count', 0)}")

        lines.append("")
        lines.append("-" * 70)
        lines.append(f"【{get_message('section_vital_signs', lang)}】")
        lines.append("-" * 70)

        vs = report_data.get('vital_stats', {})
        for indicator, stats in vs.items():
            label = get_indicator_label(indicator, lang)
            lines.append(f"  {label}:")
            lines.append(f"    {get_message('th_latest', lang)}: {stats.get('latest', na)}  "
                         f"({t('range_format', lang, min=stats.get('min', na), max=stats.get('max', na), mean=stats.get('mean', na))})")

        # 告警摘要
        lines.append("")
        lines.append("-" * 70)
        lines.append(f"【{get_message('section_alert_summary', lang)}】")
        lines.append("-" * 70)

        summary = report_data.get('alert_summary', {})
        lines.append(f"  {get_message('alert_total', lang)}: {summary.get('total', 0)}")

        by_sev = summary.get('by_severity', {})
        if by_sev:
            lines.append(f"  {get_message('by_severity', lang)}:")
            for sev in ['critical', 'high', 'medium', 'low']:
                if sev in by_sev:
                    lines.append(f"    - {get_severity_label(sev, lang)}: {by_sev[sev]}")

        by_rule = summary.get('by_rule', {})
        if by_rule:
            lines.append(f"  {get_message('by_rule', lang)}:")
            for rule, count in by_rule.items():
                lines.append(f"    - {rule}: {count}")

        # 严重告警详情
        critical = summary.get('critical_list', [])
        if critical:
            lines.append(f"  {get_message('critical_alerts', lang)}:")
            for a in critical[:5]:
                lines.append(f"    [{a.get('triggered_at', na)}] {a.get('rule_name', na)}")

        high = summary.get('high_list', [])
        if high:
            lines.append(f"  {get_message('high_alerts', lang)}:")
            for a in high[:5]:
                lines.append(f"    [{a.get('triggered_at', na)}] {a.get('rule_name', na)}")

        # 异常指标
        abnormal = report_data.get('abnormal_indicators', [])
        if abnormal:
            lines.append("")
            lines.append("-" * 70)
            lines.append(f"【{get_message('section_abnormal', lang)}】")
            lines.append("-" * 70)
            for item in abnormal:
                lines.append(f"  - {get_indicator_label(item['indicator'], lang)}: {t('abnormal_times', lang, count=item['count'])}")

        # AI 观察日志
        obs_log = report_data.get('observation_log')
        if obs_log:
            lines.append("")
            lines.append("-" * 70)
            lines.append(f"【{get_message('section_observation_log', lang)}】")
            lines.append("-" * 70)
            lines.append(obs_log)

        lines.append("")
        lines.append("=" * 70)
        lines.append(f"  {get_message('report_end', lang)}")
        lines.append("=" * 70)

        return "\n".join(lines)

    def generate_markdown_report(self, data: Optional[Dict[str, Any]] = None, lang: Optional[str] = None) -> str:
        """
        生成 Markdown 格式报告

        Args:
            data: 报告数据
            lang: Language code override

        Returns:
            Markdown 格式报告
        """
        report_data = data or self.report_data
        if report_data is None:
            return f"**{get_message('error_no_report_data', lang or self.lang)}**"

        lang = lang or self.lang
        na = get_message("not_available", lang)

        md = []
        md.append(f"# {get_message('report_title', lang)}")
        md.append("")
        md.append(f"**{get_message('patient_id', lang)}**: `{report_data['patient_id']}`  ")
        md.append(f"**{get_message('generated_at', lang)}**: {report_data['generated_at'].strftime('%Y-%m-%d %H:%M:%S')}  ")
        md.append(f"**{get_message('record_count', lang)}**: {report_data.get('record_count', 0)}  ")

        tr = report_data.get('time_range')
        if tr and tr[0] and tr[1]:
            md.append(f"**{get_message('data_time_range', lang)}**: {tr[0].strftime('%Y-%m-%d %H:%M')} ~ {tr[1].strftime('%Y-%m-%d %H:%M')}  ")

        md.append("")

        # 生命体征概览
        md.append(f"## {get_message('section_vital_signs', lang)}")
        md.append("")
        md.append(f"| {get_message('th_indicator', lang)} | {get_message('th_latest', lang)} | {get_message('th_min', lang)} | {get_message('th_max', lang)} | {get_message('th_mean', lang)} |")
        md.append("|------|--------|--------|--------|--------|")

        vs = report_data.get('vital_stats', {})
        for indicator in ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']:
            if indicator in vs:
                stats = vs[indicator]
                label = get_indicator_label(indicator, lang)
                md.append(f"| {label} | {stats.get('latest', na)} | "
                          f"{stats.get('min', na)} | {stats.get('max', na)} | "
                          f"{stats.get('mean', na)} |")
        md.append("")

        # 告警摘要
        md.append(f"## {get_message('section_alert_summary', lang)}")
        md.append("")
        summary = report_data.get('alert_summary', {})
        md.append(f"**{get_message('alert_total', lang)}**: {summary.get('total', 0)}  ")
        md.append("")

        by_sev = summary.get('by_severity', {})
        if by_sev:
            md.append(f"### {get_message('by_severity', lang)}")
            md.append("")
            for sev in ['critical', 'high', 'medium', 'low']:
                if sev in by_sev:
                    emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(sev, "⚪")
                    md.append(f"- {emoji} **{get_severity_label(sev, lang)}**: {by_sev[sev]}")
            md.append("")

        # 告警列表
        all_alerts = report_data.get('alerts', [])
        if all_alerts:
            md.append(f"### {get_message('section_alert_list', lang)}")
            md.append("")
            # 按严重程度排序
            sorted_alerts = sorted(
                all_alerts,
                key=lambda x: self.SEVERITY_ORDER.get(x.get('severity', 'medium'), 2)
            )
            for alert in sorted_alerts[:20]:
                sev = alert.get('severity', 'medium')
                emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(sev, "⚪")
                time_str = alert.get('triggered_at', na)
                if hasattr(time_str, 'strftime'):
                    time_str = time_str.strftime('%m-%d %H:%M')
                md.append(f"{emoji} `[{get_severity_label(sev, lang)}]` {alert.get('rule_name', na)} "
                          f"@ {time_str}")
            md.append("")

        # 异常指标
        abnormal = report_data.get('abnormal_indicators', [])
        if abnormal:
            md.append(f"## {get_message('section_abnormal_ml', lang)}")
            md.append("")
            for item in abnormal:
                label = get_indicator_label(item['indicator'], lang)
                md.append(f"- **{label}**: {t('abnormal_times', lang, count=item['count'])}")
            md.append("")

        # AI 观察日志
        obs_log = report_data.get('observation_log')
        if obs_log:
            md.append(f"## {get_message('section_observation_log', lang)}")
            md.append("")
            md.append("> " + obs_log.replace("\n", "\n> "))
            md.append("")

        md.append("---")
        md.append(f"*{get_message('footer_auto_generated', lang)}*")

        return "\n".join(md)

    def generate_html_report(self, data: Optional[Dict[str, Any]] = None, lang: Optional[str] = None) -> str:
        """
        生成 HTML 格式报告

        Args:
            data: 报告数据
            lang: Language code override

        Returns:
            HTML 格式报告
        """
        report_data = data or self.report_data
        if report_data is None:
            lang = lang or self.lang
            error_msg = get_message("error_no_report_data", lang)
            return f"<html><body><h1>{error_msg}</h1></body></html>"

        lang = lang or self.lang
        na = get_message("not_available", lang)

        tr = report_data.get('time_range')
        time_range_str = ""
        if tr and tr[0] and tr[1]:
            time_range_str = f"{tr[0].strftime('%Y-%m-%d %H:%M')} ~ {tr[1].strftime('%Y-%m-%d %H:%M')}"

        # 生成告警行
        all_alerts = report_data.get('alerts', [])
        sorted_alerts = sorted(
            all_alerts,
            key=lambda x: self.SEVERITY_ORDER.get(x.get('severity', 'medium'), 2)
        )

        alert_rows_html = ""
        for alert in sorted_alerts[:30]:
            sev = alert.get('severity', 'medium')
            time_val = alert.get('triggered_at')
            time_str = time_val.strftime('%m-%d %H:%M') if hasattr(time_val, 'strftime') else str(time_val)
            badge_color = {"critical": "#dc3545", "high": "#fd7e14", "medium": "#ffc107", "low": "#28a745"}.get(sev, "#6c757d")
            alert_rows_html += f"""
            <tr>
                <td><span class="badge" style="background-color:{badge_color}">{get_severity_label(sev, lang)}</span></td>
                <td>{alert.get('rule_name', na)}</td>
                <td>{time_str}</td>
                <td>{get_severity_description(sev, lang)}</td>
            </tr>"""

        # 异常指标
        abnormal = report_data.get('abnormal_indicators', [])
        abnormal_html = ""
        for item in abnormal:
            label = get_indicator_label(item['indicator'], lang)
            abnormal_html += f"<li><strong>{label}</strong>: {t('abnormal_times', lang, count=item['count'])}</li>"

        # 观察日志
        obs_log = report_data.get('observation_log', '')
        obs_html = ""
        if obs_log:
            obs_html = f"<div class='observation-log'><pre>{self._escape_html(obs_log)}</pre></div>"

        summary = report_data.get('alert_summary', {})
        data_status = get_message('data_status_normal', lang) if not abnormal else get_message('data_status_attention', lang)
        html_lang = "zh-CN" if lang == "zh" else "en-US"

        html = f"""<!DOCTYPE html>
<html lang="{html_lang}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{get_message('report_title', lang)} - {report_data['patient_id']}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
               line-height: 1.6; color: #333; background: #f5f5f5; padding: 20px; }}
        .container {{ max-width: 900px; margin: 0 auto; background: #fff;
                     border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); overflow: hidden; }}
        .header {{ background: linear-gradient(135deg, #007bff, #0056b3); color: white; padding: 30px; }}
        .header h1 {{ font-size: 1.8em; margin-bottom: 10px; }}
        .header .meta {{ opacity: 0.9; font-size: 0.9em; }}
        .content {{ padding: 30px; }}
        h2 {{ color: #007bff; border-bottom: 2px solid #007bff; padding-bottom: 8px; margin: 25px 0 15px; font-size: 1.3em; }}
        h2:first-child {{ margin-top: 0; }}
        .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 15px 0; }}
        .meta-item {{ background: #f8f9fa; padding: 12px 15px; border-radius: 5px; }}
        .meta-item label {{ font-weight: bold; color: #666; font-size: 0.85em; display: block; }}
        .meta-item .value {{ font-size: 1.1em; color: #333; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th {{ background: #007bff; color: white; padding: 12px; text-align: left; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid #eee; }}
        tr:hover {{ background: #f8f9fa; }}
        .badge {{ padding: 3px 8px; border-radius: 3px; color: white; font-size: 0.8em; font-weight: bold; }}
        .vital-table th:first-child, .vital-table td:first-child {{ width: 120px; }}
        .no-data {{ color: #999; font-style: italic; }}
        .observation-log {{ background: #f8f9fa; padding: 15px; border-radius: 5px;
                          border-left: 4px solid #007bff; margin-top: 15px; }}
        .observation-log pre {{ white-space: pre-wrap; font-size: 0.95em; line-height: 1.5; }}
        .abnormal-list {{ list-style: none; padding: 0; }}
        .abnormal-list li {{ background: #fff3cd; padding: 8px 12px; margin: 5px 0; border-radius: 4px;
                           border-left: 4px solid #ffc107; }}
        .footer {{ text-align: center; padding: 20px; color: #999; font-size: 0.85em; border-top: 1px solid #eee; }}
        .summary-box {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 15px 0; }}
        .summary-item {{ text-align: center; padding: 15px; border-radius: 5px; }}
        .summary-item.critical {{ background: #dc3545; color: white; }}
        .summary-item.high {{ background: #fd7e14; color: white; }}
        .summary-item.medium {{ background: #ffc107; color: #333; }}
        .summary-item.low {{ background: #28a745; color: white; }}
        .summary-item .num {{ font-size: 2em; font-weight: bold; }}
        .summary-item .label {{ font-size: 0.8em; opacity: 0.9; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🩺 {get_message('report_title', lang)}</h1>
            <div class="meta">
                <div>{get_message('patient_id', lang)}: <strong>{report_data['patient_id']}</strong></div>
                <div>{get_message('generated_at', lang)}: {report_data['generated_at'].strftime('%Y-%m-%d %H:%M:%S')}</div>
                <div>{get_message('data_time_range', lang)}: {time_range_str}</div>
            </div>
        </div>

        <div class="content">
            <!-- 概览 -->
            <h2>📊 {get_message('section_overview', lang)}</h2>
            <div class="meta-grid">
                <div class="meta-item">
                    <label>{get_message('record_count', lang)}</label>
                    <div class="value">{report_data.get('record_count', 0)}</div>
                </div>
                <div class="meta-item">
                    <label>{get_message('alert_total', lang)}</label>
                    <div class="value">{summary.get('total', 0)}</div>
                </div>
                <div class="meta-item">
                    <label>{get_message('abnormal_count', lang)}</label>
                    <div class="value">{len(abnormal)}</div>
                </div>
                <div class="meta-item">
                    <label>{get_message('data_status', lang)}</label>
                    <div class="value">{data_status}</div>
                </div>
            </div>

            <!-- 告警摘要 -->
            <h2>⚠️ {get_message('section_alert_summary', lang)}</h2>
            {self._generate_alert_summary_html(report_data.get('alert_summary', {}), lang)}

            <!-- 生命体征表格 -->
            <h2>📈 {get_message('section_vital_details', lang)}</h2>
            <table class="vital-table">
                <thead>
                    <tr>
                        <th>{get_message('th_indicator', lang)}</th>
                        <th>{get_message('th_latest', lang)}</th>
                        <th>{get_message('th_min', lang)}</th>
                        <th>{get_message('th_max', lang)}</th>
                        <th>{get_message('th_mean', lang)}</th>
                    </tr>
                </thead>
                <tbody>
                    {self._generate_vital_rows_html(report_data.get('vital_stats', {}), lang)}
                </tbody>
            </table>

            <!-- 异常指标 -->
            {f'''<h2>🔍 {get_message('section_abnormal_ml', lang)}</h2>
            <ul class="abnormal-list">
                {abnormal_html}
            </ul>''' if abnormal else ''}

            <!-- 告警列表 -->
            <h2>📋 {get_message('section_alert_list', lang)}</h2>
            {f'''<table>
                <thead>
                    <tr><th>{get_message('th_severity', lang)}</th><th>{get_message('th_alert_name', lang)}</th><th>{get_message('th_trigger_time', lang)}</th><th>{get_message('th_description', lang)}</th></tr>
                </thead>
                <tbody>
                    {alert_rows_html}
                </tbody>
            </table>''' if all_alerts else f'<p class="no-data">{get_message("no_alerts", lang)}</p>'}

            <!-- AI 观察日志 -->
            {f'''<h2>🤖 {get_message('section_observation_log', lang)}</h2>
            {obs_html}''' if obs_log else ''}
        </div>

        <div class="footer">
            {get_message('report_footer', lang)} | {get_message('report_footer_disclaimer', lang)}
        </div>
    </div>
</body>
</html>"""

        return html

    def _generate_alert_summary_html(self, summary: Dict[str, Any], lang: str = 'zh') -> str:
        """生成告警摘要 HTML"""
        by_sev = summary.get('by_severity', {})

        items_html = ""
        for sev in ['critical', 'high', 'medium', 'low']:
            count = by_sev.get(sev, 0)
            if count > 0:
                items_html += f"""
                <div class="summary-item {sev}">
                    <div class="num">{count}</div>
                    <div class="label">{get_severity_label(sev, lang)}</div>
                </div>"""

        if not items_html:
            return f'<p class="no-data">{get_message("no_alert_summary", lang)}</p>'

        return f'<div class="summary-box">{items_html}</div>'

    def _generate_vital_rows_html(self, vital_stats: Dict[str, Any], lang: str = 'zh') -> str:
        """生成生命体征表格行 HTML"""
        na = get_message("not_available", lang)
        rows = ""
        for indicator in ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']:
            if indicator in vital_stats:
                stats = vital_stats[indicator]
                label = get_indicator_label(indicator, lang)
                rows += f"""
                    <tr>
                        <td><strong>{label}</strong></td>
                        <td>{stats.get('latest', na)}</td>
                        <td>{stats.get('min', na)}</td>
                        <td>{stats.get('max', na)}</td>
                        <td>{stats.get('mean', na)}</td>
                    </tr>"""
        return rows

    def _escape_html(self, text: str) -> str:
        """转义 HTML 特殊字符"""
        return (text
                .replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
                .replace('"', '&quot;')
                .replace("'", '&#39;'))

    def _indicator_label(self, indicator: str) -> str:
        """获取指标中文标签（向后兼容）"""
        return get_indicator_label(indicator, 'zh')

    def _severity_description(self, severity: str) -> str:
        """获取严重程度描述（向后兼容）"""
        return get_severity_description(severity, 'zh')

    def export_report(
        self,
        output_path: str,
        format: str = 'text',
        data: Optional[Dict[str, Any]] = None,
        lang: Optional[str] = None
    ) -> None:
        """
        导出报告到文件

        Args:
            output_path: 输出文件路径
            format: 报告格式 ('text', 'md', 'html')
            data: 报告数据
            lang: Language code override
        """
        lang = lang or self.lang
        if format == 'text':
            content = self.generate_text_report(data, lang)
        elif format == 'md':
            content = self.generate_markdown_report(data, lang)
        elif format == 'html':
            content = self.generate_html_report(data, lang)
        else:
            raise ValueError(t("error_unsupported_format", lang, format=format))

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)

        logger.info(f"报告已导出至: {output_path} (格式: {format}, 语言: {lang})")

    def get_report_data(self) -> Optional[Dict[str, Any]]:
        """获取当前报告数据"""
        return self.report_data
