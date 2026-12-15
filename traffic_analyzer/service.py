"""Application pipeline independent of command-line argument parsing."""
import json
import logging
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

from .detectors import detect_daily_anomalies, detect_monthly_anomalies, detect_regime_changes
from .events import event_frame
from .baseline import build_context
from .quality import prepare_data
from .models import AnalysisConfig, AnalysisError, AnalysisResult, SourceIssue
from .parser import parse_traffic_excel
from .reporting import export_anomalies_to_excel
from .sources import FileSource
from .validation import InputValidationError
from .balance import monthly_balance_summary,systematic_balance_events

logger = logging.getLogger(__name__)


def run_analysis(sources: Iterable[FileSource], config: AnalysisConfig) -> AnalysisResult:
    frames = []
    issues = []
    limits = config.limits
    batch = list(islice(sources, limits.max_files + 1))
    if len(batch) > limits.max_files:
        raise AnalysisError("Превышен лимит количества входных файлов.")
    records_read = 0
    for source in batch:
        logger.info("Чтение %s", source.name)
        try:
            with source.materialize() as path:
                frame = parse_traffic_excel(path, limits=limits)
        except (InputValidationError, OSError, BadZipFile, InvalidFileException, ParseError) as exc:
            issues.append(SourceIssue(source.name, str(exc)))
            logger.warning("Пропущен %s: %s", source.name, exc)
            continue
        records_read += len(frame)
        if records_read > limits.max_records:
            raise AnalysisError("Превышен лимит почасовых записей задания.")
        frames.append(frame)

    if not frames:
        details = "; ".join(f"{issue.source}: {issue.message}" for issue in issues)
        raise AnalysisError("Нет пригодных данных для анализа." + (f" {details}" if details else ""))

    data = pd.concat(frames, ignore_index=True)
    if config.daily_date is None and data.duplicated(["road_section", "timestamp"]).any():
        raise AnalysisError(
            "Найдены повторяющиеся записи «участок + время». "
            "Уберите перекрывающиеся выгрузки или разрешите конфликты перед анализом."
        )
    try:
        prepared = prepare_data(data, config=config)
    except (ValueError, OverflowError) as exc:
        raise AnalysisError(str(exc)) from exc
    logger.info("Расчёт общей нормы по сопоставимым дням")
    context = build_context(prepared, config)
    daily = detect_daily_anomalies(context)
    monthly = regimes = persistent = event_frame([])
    if config.daily_date is None:
        monthly = detect_monthly_anomalies(context)
        audit = monthly_balance_summary(prepared.balance_details, config)
        persistent = systematic_balance_events(prepared.balance_details, audit, config)
        if not persistent.empty:
            monthly = pd.DataFrame(monthly.to_dict("records") + persistent.to_dict("records"), columns=monthly.columns)
        regimes = detect_regime_changes(context)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "traffic_anomalies_report.xlsx"
    export_anomalies_to_excel(daily, monthly, report_path, context=context, regimes=regimes, source_issues=issues)
    plots_dir = None
    plot_count = plotted_day_count = omitted_plot_count = 0
    section_count = prepared.daily["road_section"].nunique()
    if config.generate_plots:
        from .plots import generate_anomaly_plots, generate_monthly_plots
        from .systematic_plots import generate_systematic_plots
        plots_dir = output_dir / "plots"
        overview_count = section_count if config.daily_date is None and config.plot_monthly_overview else 0
        batch = generate_anomaly_plots(context, daily, plots_dir, max_files=limits.max_charts,
                                       reserved_files=len(persistent) + overview_count)
        remaining = limits.max_charts - batch.file_count
        period_limit = min(len(persistent), remaining)
        overview_limit = min(overview_count, remaining - period_limit)
        periods = generate_systematic_plots(context, plots_dir / "systematic", summary=audit, max_files=period_limit) if period_limit else []
        overviews = generate_monthly_plots(context, monthly, plots_dir / "months", max_files=overview_limit) if overview_limit else []
        plotted_day_count = batch.day_count
        plot_count = batch.file_count + len(periods) + len(overviews)
        omitted_plot_count = batch.omitted_count + len(persistent) - len(periods) + overview_count - len(overviews)
        manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
        manifest.update({
            "daily_file_count": batch.file_count,
            "period_charts": [dict(row, file="systematic/" + row["file"]) for row in periods],
            "overview_charts": [dict(row, file="months/" + row["file"]) for row in overviews],
            "file_count": plot_count,
            "omitted_charts": omitted_plot_count,
        })
        with TemporaryDirectory(prefix=".plot-index-", dir=plots_dir) as temporary_dir:
            temporary_index = Path(temporary_dir) / batch.manifest_path.name
            temporary_index.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary_index.replace(batch.manifest_path)

    return AnalysisResult(
        record_count=len(data),
        section_count=section_count,
        daily_event_count=len(daily),
        anomalous_day_count=0 if daily.empty else len(daily[["Участок дороги", "Дата"]].drop_duplicates()),
        monthly_event_count=len(monthly),
        anomalous_month_count=0 if monthly.empty else len(monthly.assign(month=monthly["Начало"].dt.to_period("M"))[["Участок дороги", "month"]].drop_duplicates()),
        report_path=report_path,
        plots_dir=plots_dir,
        source_issues=tuple(issues),
        quality_event_count=int(daily["Категория"].eq("Качество данных").sum()),
        regime_event_count=len(regimes),
        plot_count=plot_count,
        plotted_day_count=plotted_day_count,
        systematic_event_count=len(persistent),
        omitted_plot_count=omitted_plot_count,
    )
