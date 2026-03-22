"""
导出模块
支持将告警数据和分析结果导出为 CSV、Excel、JSON 格式
"""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def export_alerts_csv(alerts: List[Dict[str, Any]], output_path: str) -> None:
    """
    将告警数据导出为 CSV 文件

    Args:
        alerts: 告警列表
        output_path: 输出文件路径
    """
    if not alerts:
        logger.warning("没有告警数据需要导出")
        # 创建带表头的空文件
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['rule_id', 'rule_name', 'severity', 'triggered_at', 'indicator', 'value', 'details'])
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for alert in alerts:
        details = alert.get('details', {})
        row = {
            'rule_id': alert.get('rule_id', ''),
            'rule_name': alert.get('rule_name', ''),
            'severity': alert.get('severity', ''),
            'triggered_at': _format_datetime(alert.get('triggered_at')),
            'indicator': details.get('indicator', ''),
            'value': _format_value(details.get('value')),
            'details': json.dumps(details, ensure_ascii=False, indent=2)
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"告警数据已导出至: {output_path}")


def export_alerts_excel(alerts: List[Dict[str, Any]], output_path: str) -> None:
    """
    将告警数据导出为 Excel 文件

    Args:
        alerts: 告警列表
        output_path: 输出文件路径
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        logger.error("openpyxl 未安装，请使用 pip install openpyxl")
        raise

    if not alerts:
        logger.warning("没有告警数据需要导出")
        # 创建带表头的空 Excel 文件
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "告警列表"
        headers = ['规则ID', '规则名称', '严重程度', '触发时间', '指标', '值', '详细信息']
        ws.append(headers)
        _style_excel_headers(ws)
        wb.save(output_path)
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 创建工作簿
    wb = openpyxl.Workbook()

    # Sheet 1: 告警列表
    ws = wb.active
    ws.title = "告警列表"

    # 标题行
    headers = ['规则ID', '规则名称', '严重程度', '触发时间', '指标', '值', '详细信息']
    ws.append(headers)
    _style_excel_headers(ws)

    # 严重程度颜色映射
    severity_colors = {
        'critical': 'FF0000',  # 红色
        'high': 'FF6600',      # 橙色
        'medium': 'FFFF00',    # 黄色
        'low': '00FF00'        # 绿色
    }

    for alert in alerts:
        details = alert.get('details', {})
        row = [
            alert.get('rule_id', ''),
            alert.get('rule_name', ''),
            alert.get('severity', ''),
            _format_datetime(alert.get('triggered_at')),
            details.get('indicator', ''),
            _format_value(details.get('value')),
            json.dumps(details, ensure_ascii=False)
        ]
        ws.append(row)

        # 根据严重程度设置行颜色
        severity = alert.get('severity', '').lower()
        if severity in severity_colors:
            cell = ws.cell(row=ws.max_row, column=3)
            cell.fill = PatternFill(
                start_color=severity_colors[severity],
                end_color=severity_colors[severity],
                fill_type='solid'
            )

    # 调整列宽
    column_widths = [15, 20, 12, 22, 15, 12, 50]
    for i, width in enumerate(column_widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = width

    # Sheet 2: 告警摘要
    ws_summary = wb.create_sheet("告警摘要")

    # 统计各严重程度告警数量
    severity_counts: Dict[str, int] = {}
    rule_counts: Dict[str, int] = {}

    for alert in alerts:
        severity = alert.get('severity', 'unknown')
        rule_id = alert.get('rule_id', 'unknown')

        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        rule_counts[rule_id] = rule_counts.get(rule_id, 0) + 1

    ws_summary.append(["告警统计"])
    ws_summary.append([])
    ws_summary.append(["按严重程度统计"])
    ws_summary.append(["严重程度", "数量"])
    for sev, count in sorted(severity_counts.items()):
        ws_summary.append([sev, count])

    ws_summary.append([])
    ws_summary.append(["按规则统计"])
    ws_summary.append(["规则ID", "数量"])
    for rule_id, count in sorted(rule_counts.items()):
        ws_summary.append([rule_id, count])

    ws_summary.column_dimensions['A'].width = 20
    ws_summary.column_dimensions['B'].width = 10

    wb.save(output_path)
    logger.info(f"告警数据已导出至: {output_path}")


def export_full_report_json(analysis_result: Dict[str, Any], output_path: str) -> None:
    """
    导出完整分析结果为 JSON 文件

    Args:
        analysis_result: 分析结果字典
        output_path: 输出文件路径
    """
    # 序列化时处理特殊类型
    def json_serializer(obj: Any) -> Any:
        if isinstance(obj, (datetime, pd.Timestamp)):
            return obj.isoformat()
        if hasattr(obj, 'to_dict'):
            return obj.to_dict()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        raise TypeError(f"类型 {type(obj)} 不可序列化")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 构建可序列化的结果
    serializable_result = _make_serializable(analysis_result)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_result, f, ensure_ascii=False, indent=2)

    logger.info(f"完整分析结果已导出至: {output_path}")


def _make_serializable(obj: Any) -> Any:
    """递归地将对象转换为可JSON序列化的格式"""
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    elif isinstance(obj, list):
        return [_make_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: _make_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        return str(obj)


def _format_datetime(dt: Any) -> str:
    """格式化日期时间"""
    if dt is None:
        return ''
    if isinstance(dt, (datetime, pd.Timestamp)):
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    return str(dt)


def _format_value(value: Any) -> str:
    """格式化值"""
    if value is None:
        return ''
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _style_excel_headers(ws: Any) -> None:
    """设置Excel表头样式"""
    from openpyxl.styles import Font, Alignment, PatternFill

    header_font = Font(bold=True, color='FFFFFF')
    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    header_alignment = Alignment(horizontal='center', vertical='center')

    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment


class Exporter:
    """导出器类 - 整合所有导出功能"""

    def __init__(self):
        self.last_export_path: Optional[str] = None

    def export_alerts(
        self,
        alerts: List[Dict[str, Any]],
        output_path: str,
        format: str = 'csv'
    ) -> None:
        """
        导出告警数据

        Args:
            alerts: 告警列表
            output_path: 输出文件路径
            format: 导出格式 ('csv' 或 'excel')
        """
        if format.lower() == 'csv':
            export_alerts_csv(alerts, output_path)
        elif format.lower() in ('excel', 'xlsx'):
            export_alerts_excel(alerts, output_path)
        else:
            raise ValueError(f"不支持的格式: {format}，支持的格式: csv, excel")

        self.last_export_path = output_path

    def export_analysis_result(
        self,
        analysis_result: Dict[str, Any],
        output_path: str
    ) -> None:
        """
        导出完整分析结果

        Args:
            analysis_result: 分析结果字典
            output_path: 输出文件路径
        """
        export_full_report_json(analysis_result, output_path)
        self.last_export_path = output_path
