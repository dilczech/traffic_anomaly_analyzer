"""Review order for traffic signals and corroboration by speed."""
from dataclasses import dataclass
from datetime import date

import pandas as pd

CHECK = "Проверить"
FIRST = "Проверить в первую очередь"
HOURLY_DROP = "Часовой спад интенсивности"
SPEED_EVIDENCE = "_speed_evidence"
NO_SPEED_MATCH = "Совпадений не найдено"

SPEED_SIGNALS = {
    "Нетипично низкая скорость": "скорость ниже нормы",
    "Низкая скорость при высокой загрузке": "низкая скорость при высокой загрузке",
}


def hourly_drop_mask(frame):
    return (
        frame["Категория"].eq("Трафик")
        & frame["Масштаб"].eq("Часы")
        & frame["Тип аномалии"].eq(HOURLY_DROP)
    )


@dataclass(frozen=True)
class ReviewInterval:
    section: str
    day: date
    start: pd.Timestamp
    end: pd.Timestamp
    signals: tuple[dict, ...]
    strongest_drop_pct: float | None
    speed_evidence: str

    @property
    def hours(self):
        return int((self.end - self.start) // pd.Timedelta(hours=1)) + 1


def review_intervals(drops):
    """Combine overlapping or consecutive drop hours within each site and day."""
    if drops.empty:
        return []
    expected = drops["Норма"].where(drops["Норма"].gt(0))
    drops = drops.assign(_drop_pct=(drops["Факт"] - expected) / expected * 100)
    intervals = []
    for (section, day), site_day in drops.groupby(["Участок дороги", "Дата"], sort=False):
        signals = []
        end = None
        ordered = site_day.sort_values(["Начало", "Конец", "Направление"])
        for signal in ordered.to_dict("records"):
            if end is not None and signal["Начало"] > end.floor("h") + pd.Timedelta(hours=1):
                intervals.append(summarize_review_interval(section, day, signals, end))
                signals = []
            end = max(end, signal["Конец"]) if signals else signal["Конец"]
            signals.append(signal)
        intervals.append(summarize_review_interval(section, day, signals, end))
    return sorted(intervals, key=lambda group: (
        not group.speed_evidence, group.hours < 2,
        group.strongest_drop_pct if group.strongest_drop_pct is not None else float("inf"),
        group.start, group.section,
    ))


def summarize_review_interval(section, day, signals, end):
    evidence = dict.fromkeys(
        line for signal in signals
        if isinstance(signal.get(SPEED_EVIDENCE), str)
        for line in signal[SPEED_EVIDENCE].splitlines() if line
    )
    strongest = min((item["_drop_pct"] for item in signals if pd.notna(item["_drop_pct"])), default=None)
    return ReviewInterval(section, day, signals[0]["Начало"], end, tuple(signals), strongest, "\n".join(evidence))


def event_priority(event):
    if event.category == "Трафик":
        if event.scope == "Часы" and event.kind == HOURLY_DROP:
            return FIRST, "Часовой спад объёма на пригодных измерениях."
        return CHECK, "Проверка в общем списке событий."

    if event.category == "Качество данных":
        first = event.severity in {"Высокий", FIRST}
        priority = FIRST if first else CHECK
        if event.kind == "Неполный или непригодный месяц":
            return priority, "Пригодность месяца ниже установленного порога."
        if event.kind == "Систематическое расхождение учёта":
            return priority, "Повторяются значительные расхождения учёта." if first else "Повторяются небольшие расхождения учёта."
        duration = int((event.end - event.start).total_seconds() / 3600) + 1
        return priority, f"Дефект затрагивает {duration} последовательных часов." if first else f"Локальный дефект качества ({duration} ч)."

    if event.scope == "Период":
        return FIRST, "Устойчивое изменение на нескольких полных сутках."
    return CHECK, "Сработала проверка. Требуется ручная оценка."


def annotate_speed_evidence(frame):
    """Link speed evidence to drops on the same site and overlapping hours."""
    result = frame.copy()
    result[SPEED_EVIDENCE] = None
    drops = result[hourly_drop_mask(result)]
    speeds = result[
        result["Категория"].eq("Трафик")
        & result["Масштаб"].eq("Часы")
        & result["Тип аномалии"].isin(SPEED_SIGNALS)
        & result["Направление"].isin(("Прямое", "Обратное"))
    ]
    speed_groups = {key: group for key, group in speeds.groupby(["Участок дороги", "Дата"], sort=False)}
    for key, group in drops.groupby(["Участок дороги", "Дата"], sort=False):
        local_speeds = speed_groups.get(key)
        if local_speeds is None:
            continue
        for index, drop in group.iterrows():
            overlaps = local_speeds[
                local_speeds["Начало"].le(drop["Конец"])
                & local_speeds["Конец"].ge(drop["Начало"])
            ]
            if drop["Направление"] != "Оба":
                overlaps = overlaps[overlaps["Направление"].eq(drop["Направление"])]
            evidence = []
            for _, speed in overlaps.iterrows():
                start = max(drop["Начало"], speed["Начало"])
                end = min(drop["Конец"], speed["Конец"])
                reason = SPEED_SIGNALS[speed["Тип аномалии"]]
                evidence.append(f"{speed['Направление']} {start:%H:%M}–{end:%H:%M}, {reason}")
            if evidence:
                result.at[index, SPEED_EVIDENCE] = "\n".join(dict.fromkeys(evidence))
    return result
