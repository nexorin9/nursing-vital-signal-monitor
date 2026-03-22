"""
护理预警哨兵 - CLI 主入口
整合所有模块，提供命令行界面进行护理记录分析和告警生成
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Optional, List

# 设置项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DataLoader
from src.time_series_analyzer import TimeSeriesAnalyzer
from src.alert_engine import AlertEngine
from src.anomaly_detector import AnomalyDetector
from src.nursing_narrator import NursingNarrator
from src.report_generator import ReportGenerator
from src.exporter import Exporter
from src.logger import setup_logger
from i18n import get_message

__version__ = "0.1.0"
__author__ = "护理预警哨兵开发团队"

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False, quiet: bool = False, log_file: Optional[str] = None) -> None:
    """配置日志系统（使用统一的 logger 模块）"""
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    setup_logger(level=level, log_file=log_file)


def load_data(input_path: str) -> DataLoader:
    """加载护理记录数据"""
    loader = DataLoader()

    suffix = Path(input_path).suffix.lower()
    if suffix == '.csv':
        loader.load_csv(input_path)
    elif suffix == '.json':
        loader.load_json(input_path)
    else:
        raise ValueError(f"不支持的文件格式: {suffix}，支持的格式: .csv, .json")

    return loader


def analyze_patient(
    patient_id: str,
    loader: DataLoader,
    rules_config: Optional[str] = None,
    use_llm: bool = True,
    no_llm_fallback: bool = False,
    lang: str = 'zh'
) -> dict:
    """
    分析单个患者的护理记录

    Args:
        patient_id: 患者ID
        loader: 数据加载器
        rules_config: 告警规则配置（YAML字符串或文件路径）
        use_llm: 是否使用 LLM 生成观察日志
        no_llm_fallback: 是否在 LLM 不可用时降级到模板
        lang: Language code ('zh' or 'en')

    Returns:
        分析结果字典
    """
    # 1. 获取患者数据
    patient_data = loader.get_patient_data(patient_id)
    if patient_data.empty:
        logger.warning(f"未找到患者 {patient_id} 的数据")
        return {}

    logger.info(f"正在分析患者 {patient_id}，共 {len(patient_data)} 条记录")

    # 2. 时序分析
    analyzer = TimeSeriesAnalyzer(patient_data)

    # 3. 告警评估
    alert_engine = AlertEngine()
    if rules_config:
        if Path(rules_config).exists():
            alert_engine.load_rules_from_file(rules_config)
        else:
            alert_engine.load_rules_from_yaml(rules_config)
    else:
        alert_engine.load_default_rules()

    alerts = alert_engine.evaluate(patient_data)
    logger.info(f"患者 {patient_id} 触发 {len(alerts)} 条告警")

    # 4. 异常检测
    anomaly_detector = AnomalyDetector()
    anomaly_result = anomaly_detector.fit_predict(patient_data)

    # 5. AI 观察日志生成
    observation_log = None
    if use_llm:
        narrator = NursingNarrator(mock_mode=False)
        if no_llm_fallback or narrator.mock_mode:
            # 使用 mock 模式
            narrator = NursingNarrator(mock_mode=True)

        observation_log = narrator.generate_observation_log(patient_data, alerts)
        observation_log = narrator.format_log(observation_log)
        logger.info(f"患者 {patient_id} 观察日志生成完成")

    # 6. 获取时间范围
    time_range = analyzer.get_time_range(patient_id)

    # 7. 构建报告
    report_gen = ReportGenerator(lang=lang)
    report_gen.build_report_data(
        patient_id=patient_id,
        patient_data=patient_data,
        alerts=alerts,
        anomaly_result=anomaly_result,
        observation_log=observation_log,
        time_range=time_range
    )

    return {
        'patient_id': patient_id,
        'patient_data': patient_data,
        'analyzer': analyzer,
        'alerts': alerts,
        'anomaly_result': anomaly_result,
        'observation_log': observation_log,
        'report_gen': report_gen,
        'time_range': time_range
    }


def generate_report(
    result: dict,
    output_path: Optional[str] = None,
    format: str = 'md',
    lang: str = 'zh'
) -> str:
    """生成报告"""
    report_gen = result['report_gen']

    if format == 'text':
        content = report_gen.generate_text_report(lang=lang)
    elif format == 'md':
        content = report_gen.generate_markdown_report(lang=lang)
    elif format == 'html':
        content = report_gen.generate_html_report(lang=lang)
    else:
        raise ValueError(get_message("error_unsupported_format", lang, format=format))

    if output_path:
        report_gen.export_report(output_path, format, lang=lang)
        logger.info(f"报告已保存至: {output_path}")

    return content


def analyze_batch(
    loader: DataLoader,
    rules_config: Optional[str] = None,
    use_llm: bool = True,
    no_llm_fallback: bool = False,
    lang: str = 'zh'
) -> List[dict]:
    """批量分析所有患者"""
    patient_ids = loader.get_patients()
    results = []

    try:
        from tqdm import tqdm
        iterator = tqdm(patient_ids, desc="分析患者" if lang == 'zh' else "Analyzing patients")
    except ImportError:
        logger.warning("tqdm 未安装，进度显示将被禁用")
        iterator = patient_ids

    for patient_id in iterator:
        try:
            result = analyze_patient(
                patient_id=patient_id,
                loader=loader,
                rules_config=rules_config,
                use_llm=use_llm,
                no_llm_fallback=no_llm_fallback,
                lang=lang
            )
            if result:
                results.append(result)
        except Exception as e:
            logger.error(f"分析患者 {patient_id} 时出错: {e}")

    return results


def generate_summary_report(
    results: List[dict],
    output_path: Optional[str] = None,
    top_n: Optional[int] = None,
    lang: str = 'zh'
) -> str:
    """生成批量分析汇总报告"""
    lines = []
    lines.append(f"# {get_message('batch_report_title', lang)}")
    lines.append("")
    lines.append(f"**{get_message('patients_analyzed', lang)}**: {len(results)}")
    lines.append(f"**{get_message('generated_at', lang)}**: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    if not results:
        lines.append(f"*{get_message('no_data', lang)}*")
        return "\n".join(lines)

    # 按告警数量排序
    sorted_results = sorted(
        results,
        key=lambda x: len(x.get('alerts', [])),
        reverse=True
    )

    if top_n:
        sorted_results = sorted_results[:top_n]

    lines.append(f"## {get_message('section_patient_risk_ranking', lang)}")
    lines.append("")
    lines.append(f"| {get_message('th_rank', lang)} | {get_message('th_patient_id', lang)} | {get_message('th_alert_count', lang)} | {get_message('th_critical_alerts', lang)} | {get_message('th_risk_level', lang)} |")
    lines.append("|------|--------|--------|----------|----------|")

    for i, result in enumerate(sorted_results, 1):
        patient_id = result['patient_id']
        alerts = result.get('alerts', [])

        # 统计严重告警
        critical_count = sum(1 for a in alerts if a.get('severity') == 'critical')
        high_count = sum(1 for a in alerts if a.get('severity') == 'high')

        # 计算风险等级
        if critical_count > 0:
            risk_level = f"🔴 {get_message('risk_critical', lang)}"
        elif high_count > 0:
            risk_level = f"🟠 {get_message('risk_high', lang)}"
        elif len(alerts) > 0:
            risk_level = f"🟡 {get_message('risk_medium', lang)}"
        else:
            risk_level = f"🟢 {get_message('risk_low', lang)}"

        lines.append(f"| {i} | {patient_id} | {len(alerts)} | {critical_count + high_count} | {risk_level} |")

    lines.append("")
    lines.append("---")
    lines.append(f"*{get_message('footer_auto_generated', lang)}*")

    content = "\n".join(lines)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"汇总报告已保存至: {output_path}")

    return content


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        prog='nursing-vital-signal-monitor',
        description='护理预警哨兵 - 实时分析护理记录，预测患者病情恶化风险',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 分析单个患者（中文报告）
  python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md

  # 分析单个患者（英文报告）
  python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md --lang en

  # 批量分析
  python -m src.main --input data/nursing_records_sample.csv --batch --summary-output summary.md

  # 使用自定义规则
  python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --rules-config config/alert_rules.yaml

  # 不使用 LLM
  python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --no-llm
        """
    )

    # 基本参数
    parser.add_argument(
        '--version',
        action='version',
        version=f'%(prog)s {__version__}'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='显示详细日志'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='只显示警告和错误'
    )
    parser.add_argument(
        '--log-file',
        type=str,
        help='日志文件路径'
    )

    # 输入输出参数
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='输入数据文件路径 (CSV 或 JSON)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='输出报告文件路径'
    )
    parser.add_argument(
        '--format', '-f',
        type=str,
        choices=['text', 'md', 'html'],
        default='md',
        help='报告格式 (默认: md)'
    )

    # 患者参数
    parser.add_argument(
        '--patient-id', '-p',
        type=str,
        help='指定患者ID（若不指定且非批量模式，则列出所有患者ID）'
    )

    # 批量分析参数
    parser.add_argument(
        '--batch', '-b',
        action='store_true',
        help='批量分析模式'
    )
    parser.add_argument(
        '--summary-output',
        type=str,
        help='批量分析汇总报告输出路径'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        help='汇总报告中显示风险最高的 N 个患者'
    )

    # 规则和 LLM 参数
    parser.add_argument(
        '--rules-config',
        type=str,
        help='告警规则配置文件路径或 YAML 内容'
    )
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='不使用 LLM 生成观察日志'
    )
    parser.add_argument(
        '--no-llm-fallback',
        action='store_true',
        help='LLM 不可用时降级到模板生成'
    )

    # 语言参数
    parser.add_argument(
        '--lang',
        type=str,
        choices=['zh', 'en'],
        default='zh',
        help='报告语言 (默认: zh)'
    )

    # 导出参数
    parser.add_argument(
        '--export-alerts',
        type=str,
        metavar='PATH',
        help='导出告警数据到指定路径 (CSV 或 Excel)'
    )
    parser.add_argument(
        '--export-alerts-format',
        type=str,
        choices=['csv', 'excel', 'xlsx'],
        default='csv',
        help='告警导出格式 (默认: csv)'
    )
    parser.add_argument(
        '--export-json',
        type=str,
        metavar='PATH',
        help='导出完整分析结果为 JSON'
    )

    args = parser.parse_args()

    # 配置日志
    setup_logging(
        verbose=args.verbose,
        quiet=args.quiet,
        log_file=args.log_file
    )

    logger.info(f"护理预警哨兵 v{__version__} 启动")
    logger.info(f"输入文件: {args.input}")

    try:
        # 加载数据
        loader = load_data(args.input)
        logger.info(f"成功加载 {len(loader.get_patients())} 个患者的数据")

        if args.batch:
            # 批量分析模式
            logger.info("进入批量分析模式")
            results = analyze_batch(
                loader=loader,
                rules_config=args.rules_config,
                use_llm=not args.no_llm,
                no_llm_fallback=args.no_llm_fallback,
                lang=args.lang
            )

            # 生成汇总报告
            summary = generate_summary_report(
                results=results,
                output_path=args.summary_output,
                top_n=args.top_n,
                lang=args.lang
            )

            if not args.summary_output:
                print("\n" + summary)

            logger.info(f"批量分析完成，共分析 {len(results)} 个患者")

        elif args.patient_id:
            # 单患者分析模式
            result = analyze_patient(
                patient_id=args.patient_id,
                loader=loader,
                rules_config=args.rules_config,
                use_llm=not args.no_llm,
                no_llm_fallback=args.no_llm_fallback,
                lang=args.lang
            )

            if not result:
                logger.error(f"未找到患者 {args.patient_id} 的数据")
                sys.exit(1)

            # 生成报告
            report_content = generate_report(
                result=result,
                output_path=args.output,
                format=args.format,
                lang=args.lang
            )

            if not args.output:
                print("\n" + report_content)

            # 导出告警数据
            if args.export_alerts:
                exporter = Exporter()
                exporter.export_alerts(
                    alerts=result.get('alerts', []),
                    output_path=args.export_alerts,
                    format=args.export_alerts_format
                )
                logger.info(f"告警已导出至: {args.export_alerts}")

            # 导出完整分析结果为 JSON
            if args.export_json:
                exporter = Exporter()
                exporter.export_analysis_result(
                    analysis_result=result,
                    output_path=args.export_json
                )
                logger.info(f"分析结果已导出至: {args.export_json}")

            logger.info(f"分析完成: 患者 {args.patient_id}")

        else:
            # 列出所有患者
            patient_ids = loader.get_patients()
            print(f"\n数据中共有 {len(patient_ids)} 个患者:")
            for pid in sorted(patient_ids):
                count = len(loader.get_patient_data(pid))
                print(f"  - {pid}: {count} 条记录")

            print("\n使用 --patient-id 指定患者进行单患者分析，或使用 --batch 进行批量分析")

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"数据格式错误: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"程序执行出错: {e}")
        sys.exit(1)

    logger.info("程序正常退出")


if __name__ == '__main__':
    main()
