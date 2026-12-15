"""Export purpose-specific sheets without changing analysis data."""
from pathlib import Path
import math
from tempfile import TemporaryDirectory
from textwrap import wrap

import pandas as pd
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .legend import legend_rows
from .models import AnalysisConfig
from .events import EVENT_COLUMNS
from .priorities import CHECK, FIRST, NO_SPEED_MATCH, hourly_drop_mask
from .palette import excel_colour
from .report_notes import SHEET_NOTES
from .report_views import (
    MISSING, display_missing, first_review_view, monthly_events_view, quality_view, regime_view,
    traffic_view,
)

TABLE_HEADER_ROW = 4
FIRST_REVIEW_SHEET = "Первая проверка"
EVENT_SHEETS = (FIRST_REVIEW_SHEET, "Аномалии трафика", "Изменения режима", "События по месяцам", "Качество данных")
INTEGER_COLUMNS = {"Год", "Часов", "Опорных дней", "Опорных лет", "Минимум опорных дней",
                   "Затронуто часов", "Измерено часов", "Пригодно часов", "Ожидается часов",
                   "Длительность, дней", "Полных пригодных суток"}


def event_queue(frame):
    if "Приоритет" not in frame:
        return frame
    ordered = frame.sort_values("Приоритет", key=lambda column: column.ne(FIRST), kind="stable")
    front = [column for column in ("Участок дороги", "Приоритет", "Тип аномалии", "Проблема") if column in ordered]
    return ordered[front + [column for column in ordered if column not in front]]


def build_report_sheets(daily, monthly, *, context=None, regimes=None, source_issues=()):
    config = context.config if context is not None else AnalysisConfig()
    if daily.empty:
        daily = daily.reindex(columns=EVENT_COLUMNS)
    quality = daily[daily["Категория"].eq("Качество данных")]
    traffic = daily[daily["Категория"].eq("Трафик")]
    first_review = hourly_drop_mask(traffic)
    regimes = regimes if regimes is not None else pd.DataFrame()
    sheets = {
        FIRST_REVIEW_SHEET: first_review_view(traffic[first_review]),
        "Аномалии трафика": event_queue(traffic_view(traffic[~first_review])),
        "Изменения режима": event_queue(regime_view(regimes)),
        "События по месяцам": event_queue(monthly_events_view(monthly)),
        "Качество данных": event_queue(quality_view(quality)),
    }
    if config.daily_date is not None:
        del sheets["Изменения режима"], sheets["События по месяцам"]
    if source_issues:
        sheets["Ошибки источников"] = pd.DataFrame([
            {"Источник": issue.source, "Ошибка": issue.message,
             "Последствие": "Источник пропущен; отчёт построен по оставшимся данным"}
            for issue in source_issues
        ])
    legend = legend_rows(config)
    if config.daily_date is not None:
        for row in context.daily_reference[context.daily_reference["expected"].isna()].itertuples():
            legend.append(("Недостаточно истории", row.road_section,
                           f"Опорных дней: {row.reference_days} из {config.min_reference_days}. "
                           "Сравнение с нормой для этого участка недоступно."))
    sheets["Легенда"] = pd.DataFrame(legend, columns=["Раздел", "Обозначение", "Пояснение"])
    return sheets


def column_width(sheet, header, index):
    if header == "Статус" and sheet.max_column == 1:
        return 105
    if sheet.title == "Легенда":
        return {1: 18, 2: 35, 3: 112}[index]
    if header in {"Пояснение", "Ошибка", "Последствие", "Основание"}:
        return 66
    if header == "Сигнал скорости":
        return 46
    if header == "Детали по направлениям":
        return 88
    if header == "Часов":
        return 10
    if header == "Наибольший спад (%)":
        return 19
    if header == "Участок дороги":
        return 36
    if header in {"Проблема", "Тип аномалии", "Проверка", "Статус нормы", "Статус объёма", "Межгодовое сравнение", "Статус"}:
        return 42
    if header in {"Затронутые измерения", "Показатель"}:
        return 34
    if header in {"Начало", "Конец"}:
        return 24
    if header in {"Направление", "Приоритет", "Единица", "Единица отклонения", "Период", "Год", "Дата"}:
        return 29 if header=="Приоритет" else 17
    return 24


def write_sheet_note(sheet, last_column, *, freeze_first_column, priorities, matched_speed=None):
    title = sheet.cell(1, 1, sheet.title)
    title.font = Font(name="Calibri", size=14, bold=True, color=excel_colour("header"))
    title.alignment = Alignment(vertical="center", indent=1)
    sheet.row_dimensions[1].height = 28

    first = 2 if freeze_first_column else 1
    last = min(last_column, 5)
    if priorities or matched_speed is not None:
        sheet.merge_cells(start_row=1, start_column=2, end_row=1, end_column=last)
        if matched_speed is not None:
            summary = f"Интервалов спада: {sheet.max_row - TABLE_HEADER_ROW}. Со снижением скорости: {matched_speed}."
        else:
            summary = f"Событий: {len(priorities)}   |   В первую очередь: {priorities.count(FIRST)}"
        count = sheet.cell(1, 2, summary)
        count.font = Font(name="Calibri", size=11, bold=True, color=excel_colour("heading"))
        count.alignment = Alignment(vertical="center", indent=1)
    if freeze_first_column:
        label = sheet.cell(2, 1, "Как читать")
        label.font = Font(name="Calibri", size=11, bold=True, color=excel_colour("header"))
        label.fill = PatternFill("solid", fgColor=excel_colour("stripe"))
        label.alignment = Alignment(vertical="center", indent=1)
    if first < last:
        sheet.merge_cells(start_row=2, start_column=first, end_row=2, end_column=last)
    paragraphs = SHEET_NOTES[sheet.title]
    if last_column == 1:
        paragraphs = paragraphs[:1]
    if sheet.title == FIRST_REVIEW_SHEET and "Ошибки источников" in sheet.parent.sheetnames:
        paragraphs += ("Часть файлов пропущена. Причины указаны на листе «Ошибки источников».",)
    note = sheet.cell(2, first, "\n".join(paragraphs))
    note.font = Font(name="Calibri", size=11, color=excel_colour("text"))
    note.fill = PatternFill("solid", fgColor=excel_colour("stripe"))
    note.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
    width = sum(sheet.column_dimensions[get_column_letter(col)].width for col in range(first, last + 1))
    lines = sum(len(wrap(paragraph, width=int(width * 0.8))) for paragraph in paragraphs)
    sheet.row_dimensions[2].height = lines * 16 + 10
    sheet.row_dimensions[3].height = 8


def style_workbook(workbook):
    for sheet in workbook:
        sheet.sheet_view.showGridLines = False
        sheet.sheet_properties.tabColor = excel_colour("accent" if sheet.title == FIRST_REVIEW_SHEET else "heading" if sheet.title in EVENT_SHEETS else "reference")
        first_data_row = TABLE_HEADER_ROW + 1
        last_column, last_row = sheet.max_column, sheet.max_row
        last_letter = get_column_letter(last_column)
        freeze_first_column = last_column > 3
        sheet.freeze_panes = f"{'B' if freeze_first_column else 'A'}{first_data_row}"
        sheet.auto_filter.ref = f"A{TABLE_HEADER_ROW}:{last_letter}{last_row}"
        header_cells = sheet[TABLE_HEADER_ROW]
        headers = {cell.column: str(cell.value) for cell in header_cells}
        unit_column = next((i for i, label in headers.items() if label == "Единица"), None)
        priority_column = next((i for i, label in headers.items() if label == "Приоритет"), None)
        for cell in header_cells:
            cell.fill = PatternFill("solid", fgColor=excel_colour("header"))
            cell.font = Font(name="Calibri", size=11, bold=True, color=excel_colour("header_text"))
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            sheet.column_dimensions[cell.column_letter].width = column_width(sheet, headers[cell.column], cell.column)
        sheet.row_dimensions[TABLE_HEADER_ROW].height = 44
        priorities = [sheet.cell(row, priority_column).value for row in range(first_data_row, last_row + 1)] if priority_column else []
        speed_column = next((i for i, label in headers.items() if label == "Сигнал скорости"), None)
        matched_speed = None if speed_column is None else sum(
            sheet.cell(row, speed_column).value != NO_SPEED_MATCH for row in range(first_data_row, last_row + 1)
        )
        write_sheet_note(sheet, last_column, freeze_first_column=freeze_first_column,
                         priorities=priorities, matched_speed=matched_speed)
        for row in sheet.iter_rows(min_row=first_data_row):
            coefficient = unit_column is not None and row[unit_column - 1].value == "коэффициент"
            for cell in row:
                header = headers[cell.column]
                if header in {"Начало", "Конец"} and cell.is_date:
                    # Preserve the human-readable display in previews that ignore date formats.
                    cell.value = cell.value.strftime("%d.%m.%Y %H:%M")
                    cell.number_format = "@"
                if isinstance(cell.value, str):
                    # Prevent Excel from interpreting source text as an active cell.
                    cell.data_type = "s"
                is_missing = cell.value == MISSING
                cell.font = Font(name="Calibri", size=11, color=excel_colour("reference" if is_missing else "text"))
                cell.fill = PatternFill("solid", fgColor=excel_colour("stripe" if (cell.row - first_data_row) % 2 == 0 else "paper"))
                if cell.column == speed_column and cell.value != NO_SPEED_MATCH:
                    cell.fill = PatternFill("solid", fgColor=excel_colour("high_priority"))
                if header == "Приоритет" and cell.value in {FIRST,CHECK}:
                    # Cache the visible colour for viewers that discard Excel CF.
                    role = "high_priority" if cell.value == FIRST else "observation"
                    cell.fill = PatternFill("solid", fgColor=excel_colour(role))
                    cell.font = Font(name="Calibri", size=11, bold=cell.value == FIRST, color=excel_colour(f"{role}_text"))
                horizontal = "right" if cell.data_type == "n" or is_missing else "left"
                if sheet.title == FIRST_REVIEW_SHEET and header in {"Часов", "Наибольший спад (%)"}:
                    horizontal = "center"
                cell.alignment = Alignment(horizontal=horizontal, vertical="center", wrap_text=True, indent=1)
                if cell.is_date:
                    cell.number_format = "dd.mm.yyyy"
                elif cell.data_type == "n" and cell.value is not None:
                    if coefficient and header in {"Факт", "Ожидаемое значение / порог"}:
                        decimals = 3
                    elif header == "Робастный Z":
                        decimals = 2
                    else:
                        decimals = 0 if header in INTEGER_COLUMNS or isinstance(cell.value, int) else 1
                    # Preserve the exact decimal spelling while writing an XLSX numeric cell.
                    rounded = round(cell.value, decimals) or 0
                    cell.value = f"{rounded:.{decimals}f}"
                    cell.data_type = "n"
                    cell.number_format = "0." + "0" * decimals if decimals else "0"
            lines = max(sum(max(1, math.ceil(len(part) / max(8, sheet.column_dimensions[cell.column_letter].width - 4)))
                            for part in str(cell.value).split("\n")) for cell in row)
            sheet.row_dimensions[row[0].row].height = min(400, max(32, lines * 16 + 8))
        for index, header in headers.items():
            if header != "Приоритет" or last_row < first_data_row:
                continue
            letter = get_column_letter(index)
            target = f"{letter}{first_data_row}:{letter}{last_row}"
            for value, role in ((FIRST, "high_priority"), (CHECK, "observation")):
                sheet.conditional_formatting.add(target, CellIsRule(
                    operator="equal", formula=[f'"{value}"'],
                    fill=PatternFill("solid", fgColor=excel_colour(role)),
                ))
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        sheet.print_title_rows = f"{TABLE_HEADER_ROW}:{TABLE_HEADER_ROW}"


def export_anomalies_to_excel(daily_df, monthly_df, output_path, *, context=None, regimes=None, source_issues=()):
    sheets = build_report_sheets(daily_df, monthly_df, context=context, regimes=regimes, source_issues=source_issues)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".traffic-report-", dir=output_path.parent) as temporary_dir:
        staged_path = Path(temporary_dir) / output_path.name
        with pd.ExcelWriter(staged_path, engine="openpyxl") as writer:
            # Keep dates readable in previews that ignore Excel number formats.
            writer.book.iso_dates = True
            for name, frame in sheets.items():
                if frame.empty:
                    empty_message = "Резких часовых спадов за анализируемый период не обнаружено." if name == FIRST_REVIEW_SHEET else "В этой категории за анализируемый период срабатываний нет."
                    frame = pd.DataFrame([{"Статус": empty_message}])
                display_missing(frame).to_excel(writer, sheet_name=name, index=False, startrow=TABLE_HEADER_ROW - 1)
            style_workbook(writer.book)
        staged_path.replace(output_path)
