"""Command-line adapter for the application service."""
import argparse
from datetime import date
import logging
from pathlib import Path

from .models import AnalysisConfig, AnalysisError
from .service import run_analysis
from .sources import discover_sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Анализатор аномалий дорожного трафика")
    parser.add_argument("--input", type=Path, default=Path("input_data"), help="Папка исходных .xlsx")
    parser.add_argument("--output", type=Path, default=Path("reports"), help="Папка результатов")
    parser.add_argument("--no-plots", action="store_true", help="Сформировать только Excel-отчёт")
    parser.add_argument("--include-quality-plots", action="store_true", help="Также рисовать дни только с проблемами качества данных")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--monthly-plots", action="store_true", help="Дополнительно построить месячные обзоры")
    mode.add_argument("--daily-date", type=date.fromisoformat, metavar="ГГГГ-ММ-ДД",
                      help="Проверить одну дату и рассчитать норму только по предыдущим дням")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        sources = discover_sources(args.input)
        config = AnalysisConfig(output_dir=args.output, generate_plots=not args.no_plots,
                                plot_quality_only_days=args.include_quality_plots,
                                plot_monthly_overview=args.monthly_plots, daily_date=args.daily_date)
        result = run_analysis(sources, config)
    except (AnalysisError, OSError) as exc:
        logging.error("%s", exc)
        return 1

    print(f"Загружено записей: {result.record_count}; участков: {result.section_count}")
    if args.daily_date is not None:
        print(f"Дата ежедневного отчёта: {args.daily_date:%d.%m.%Y}")
    print(f"Срабатываний по суткам: {result.daily_event_count}; уникальных дней по участкам: {result.anomalous_day_count}")
    print(f"Событий качества данных: {result.quality_event_count}")
    if args.daily_date is None:
        print(f"Срабатываний по месяцам: {result.monthly_event_count}; уникальных месяцев по участкам: {result.anomalous_month_count}")
        print(f"Устойчивых изменений: {result.regime_event_count}")
        print(f"Месячных систематических расхождений учёта: {result.systematic_event_count}")
    print(f"Отчёт: {result.report_path}")
    if result.plots_dir is not None:
        print(f"Графики: {result.plots_dir}")
        print(f"Графиков: {result.plot_count}; дней с диагностикой по участкам: {result.plotted_day_count}")
        if result.omitted_plot_count:
            print(f"Графиков пропущено по лимиту: {result.omitted_plot_count}. Все события доступны в Excel.")
    if result.source_issues:
        print(f"Внимание: пропущено файлов: {len(result.source_issues)}. Результат частичный.")
        return 2
    return 0
