# Chinese (Simplified) messages for i18n support

MESSAGES = {
    # Report titles
    "report_title": "护理生命体征分析报告",
    "batch_report_title": "护理生命体征批量分析报告",
    "report_subtitle": "实时分析护理记录，预测患者病情恶化风险",

    # Metadata labels
    "patient_id": "患者ID",
    "generated_at": "生成时间",
    "data_time_range": "数据时间范围",
    "record_count": "记录条数",
    "alert_total": "告警总数",
    "abnormal_count": "异常指标数",
    "data_status": "数据状态",
    "data_status_normal": "正常",
    "data_status_attention": "需关注",

    # Section headers
    "section_overview": "概览",
    "section_vital_signs": "生命体征概览",
    "section_vital_details": "生命体征详情",
    "section_alert_summary": "告警摘要",
    "section_alert_list": "告警列表",
    "section_abnormal": "异常指标",
    "section_abnormal_ml": "异常指标 (ML检测)",
    "section_observation_log": "AI 护理观察日志",
    "section_patient_risk_ranking": "患者风险排序",

    # Table headers
    "th_indicator": "指标",
    "th_latest": "最新值",
    "th_min": "最小值",
    "th_max": "最大值",
    "th_mean": "平均值",
    "th_severity": "严重程度",
    "th_alert_name": "告警名称",
    "th_trigger_time": "触发时间",
    "th_description": "说明",

    # Alert summary
    "by_severity": "按严重程度",
    "by_rule": "按规则",
    "critical_alerts": "严重(critical)告警",
    "high_alerts": "高危(high)告警",
    "no_alerts": "无告警记录",
    "no_alert_summary": "无告警",

    # Risk levels
    "risk_critical": "危",
    "risk_high": "高",
    "risk_medium": "中",
    "risk_low": "低",

    # Report footer
    "report_footer": "由护理预警哨兵系统自动生成",
    "report_footer_disclaimer": "仅供参考，请结合临床判断",

    # Batch report
    "patients_analyzed": "分析患者数",

    # Ranking table headers
    "th_rank": "排名",
    "th_patient_id": "患者ID",
    "th_alert_count": "告警数",
    "th_critical_alerts": "严重告警",
    "th_risk_level": "风险等级",

    # Misc
    "no_data": "无数据",
    "not_available": "N/A",
    "range_format": "范围: {min} ~ {max}, 均值: {mean}",
    "abnormal_times": "{count} 次异常",
    "footer_auto_generated": "本报告由护理预警哨兵系统自动生成",
    "error_no_report_data": "错误：没有可用的报告数据，请先调用 build_report_data()",
    "error_unsupported_format": "不支持的报告格式: {format}，支持的格式: text, md, html",
    "report_end": "报告结束",
}

# Indicator labels
INDICATOR_LABELS = {
    "temperature": "体温 (°C)",
    "pulse": "脉搏 (次/分)",
    "respiration": "呼吸 (次/分)",
    "bp_sys": "收缩压 (mmHg)",
    "bp_dia": "舒张压 (mmHg)",
    "in_amount": "入量 (ml)",
    "out_amount": "出量 (ml)",
    "in_out_balance": "出入量平衡 (ml)",
}

# Severity descriptions
SEVERITY_DESCRIPTIONS = {
    "critical": "危及生命，需立即处理",
    "high": "高危，需密切关注",
    "medium": "中危，建议关注",
    "low": "低危，常规监测",
}

# Severity labels
SEVERITY_LABELS = {
    "critical": "CRITICAL",
    "high": "HIGH",
    "medium": "MEDIUM",
    "low": "LOW",
}
