"""Select anomalous days and dispatch one diagnostic per event type."""
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
import logging
from pathlib import Path

from .detectors import as_context
from .diagnostic_plots import SLUGS, plot_diagnostic
from .monthly_plots import generate_monthly_plots
from .priorities import HOURLY_DROP, SPEED_EVIDENCE, hourly_drop_mask, review_intervals

logger = logging.getLogger(__name__)
CHART_GROUP = ["Участок дороги", "Дата", "Тип аномалии"]


@dataclass(frozen=True)
class PlotBatch:
    file_count: int
    day_count: int
    manifest_path: Path
    omitted_count: int = 0


def select_plot_events(events, *, include_quality_only=False):
    """Keep all diagnostics on selected traffic days, not quality-only days."""
    if events.empty or include_quality_only:
        return events.copy()
    keys=["Участок дороги","Дата"]
    selected=events.loc[events["Категория"].eq("Трафик"),keys].drop_duplicates()
    return events.merge(selected,on=keys,how="inner",validate="many_to_one")


def plot_day(context, section, day, events, output_path):
    """Compatibility entry point, now accepts exactly one diagnostic type."""
    return plot_diagnostic(context,section,day,events,output_path)


def generate_anomaly_plots(data, daily_anomalies_df, output_folder, *, max_files=None, reserved_files=0):
    folder=Path(output_folder)
    folder.mkdir(parents=True,exist_ok=True)
    if daily_anomalies_df.empty:
        manifest=folder/"index.json"
        manifest.write_text(json.dumps({"day_count":0,"file_count":0,"omitted_charts":0,"charts":[]}),encoding="utf-8")
        return PlotBatch(0,0,manifest)
    context=as_context(data)
    selected=select_plot_events(daily_anomalies_df,include_quality_only=context.config.plot_quality_only_days)
    grouped = selected.groupby(CHART_GROUP)
    first_review = {}
    for interval in review_intervals(selected[hourly_drop_mask(selected)]):
        key = (interval.section, interval.day, HOURLY_DROP)
        first_review.setdefault(key, []).append(interval)
    ordered_keys = list(first_review) + [key for key in grouped.indices if key not in first_review]
    budget = context.config.limits.max_charts if max_files is None else max_files
    # Monthly reservations may reduce ordinary diagnostics, never the first-review queue.
    limit = min(budget, max(len(first_review), budget - reserved_files))
    planned = min(len(ordered_keys), limit)
    logger.info("Суточная диагностика: запланировано %s из %s графиков", planned, len(grouped))
    records=[]
    for i, key in enumerate(islice(ordered_keys, limit), 1):
        section, day, kind = key
        events = grouped.get_group(key)
        slug=SLUGS[kind]
        digest=hashlib.sha256(section.encode("utf-8")).hexdigest()[:10]
        relative=Path(f"{day}_{digest}")/f"{slug}.png"
        plot_diagnostic(context,section,day,events,folder/relative)
        chart = {"section":section,"date":str(day),"kind":kind,
                 "category":str(events["Категория"].iloc[0]),"file":relative.as_posix(),
                 "first_review": key in first_review,
                 "intervals": [manifest_interval(event) for _, event in events.iterrows()]}
        if key in first_review:
            chart["review_intervals"] = [
                {"start": str(interval.start), "end": str(interval.end), "hours": interval.hours}
                for interval in first_review[key]
            ]
        records.append(chart)
        if i%50==0:
            logger.info("Построено диагностик: %s/%s",i,planned)
    day_count = len({(item["section"], item["date"]) for item in records})
    omitted = len(grouped) - len(records)
    manifest=folder/"index.json"
    manifest.write_text(json.dumps({"selection":"all_signals" if context.config.plot_quality_only_days else "traffic_days",
                                    "day_count":day_count,"file_count":len(records),"omitted_charts":omitted,"charts":records},ensure_ascii=False,indent=2),encoding="utf-8")
    # Reused output directories may contain files from an earlier analysis.
    # Preserve them, but make the current set unambiguous via index.json.
    return PlotBatch(len(records),day_count,manifest,omitted)


def manifest_interval(event):
    interval = {"start": str(event["Начало"]), "end": str(event["Конец"]),
                "direction": event["Направление"], "metric": event["_metric"],
                "priority": event["Уровень"]}
    evidence = event.get(SPEED_EVIDENCE)
    if isinstance(evidence, str) and evidence:
        interval["speed_evidence"] = evidence
    return interval
