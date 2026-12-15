"""Read the supported hourly traffic Excel export."""
import datetime
import re
import unicodedata
from xml.etree.ElementTree import ParseError

import openpyxl
import pandas as pd

from .validation import InputValidationError, open_validated_xlsx, validate_worksheet
from .models import InputLimits


DATE_PATTERN = re.compile(r"\d{1,2}[./]\d{1,2}[./]\d{4}\s+\d{1,2}:\d{2}(:\d{2})?")
SECTION_PATTERN = re.compile(r"^км\s*\d+(?:\s*\+\s*\d+)?(?:\s|$)", re.IGNORECASE)


def parse_timestamp(value, row_number):
    try:
        if isinstance(value, datetime.date):
            timestamp = pd.Timestamp(value)
        elif isinstance(value, str) and DATE_PATTERN.fullmatch(value.strip()):
            text = " ".join(value.strip().replace("/", ".").split())
            pattern = "%d.%m.%Y %H:%M:%S" if text.count(":") == 2 else "%d.%m.%Y %H:%M"
            timestamp = pd.Timestamp(datetime.datetime.strptime(text, pattern))
        else:
            return None
        return timestamp.as_unit("ns")
    except (ValueError, OverflowError) as exc:
        raise InputValidationError(f"Недопустимая дата измерения в строке {row_number}.") from exc


def section_heading(row, row_number, limits):
    populated = [(index, value) for index, value in enumerate(row) if value is not None and value != ""]
    if len(populated) != 1:
        return None
    index, value = populated[0]
    if index >= 6 or not isinstance(value, str) or not SECTION_PATTERN.match(value.strip()):
        return None
    label = " ".join(unicodedata.normalize("NFC", value).split())
    if len(label) > limits.max_section_name_length or any(unicodedata.category(c).startswith("C") for c in label):
        raise InputValidationError(f"Недопустимое название участка в строке {row_number}.")
    return label


def read_records(worksheet, limits):
    validate_worksheet(worksheet)
    worksheet.reset_dimensions()
    records = []
    sections = set()
    current_section = None
    for row_number, row in enumerate(worksheet.iter_rows(max_col=29, values_only=True), 1):
        if row_number > limits.max_worksheet_rows:
            raise InputValidationError("Лист превышает лимит количества строк.")
        timestamp = parse_timestamp(row[0], row_number)
        if timestamp is None:
            current_section = section_heading(row, row_number, limits) or current_section
            continue
        if current_section is None:
            raise InputValidationError(f"Перед измерением в строке {row_number} нет заголовка участка с километражем.")
        sections.add(current_section)
        if len(sections) > limits.max_sections:
            raise InputValidationError("Файл превышает лимит количества участков.")
        if len(records) >= limits.max_records:
            raise InputValidationError("Файл превышает лимит количества почасовых записей.")
        records.append([current_section, timestamp, *row[1:]])
    return records


def parse_traffic_excel(filepath, *, limits: InputLimits | None = None):
    """Read an hourly Excel export within the configured input budgets."""
    limits = limits or InputLimits()
    try:
        with open_validated_xlsx(filepath, limits) as stream:
            workbook = openpyxl.load_workbook(stream, read_only=True, data_only=True, keep_links=False)
            try:
                records = read_records(workbook.active, limits)
            finally:
                workbook.close()
    except InputValidationError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, ParseError) as exc:
        raise InputValidationError("Не удалось прочитать данные книги XLSX.") from exc

    col_names = [
        'road_section', 'timestamp',
        'vol_total', 'vol_direct', 'vol_reverse',
        'cars_total', 'cars_direct', 'cars_reverse',
        'small_trucks_total', 'small_trucks_direct', 'small_trucks_reverse',
        'med_trucks_total', 'med_trucks_direct', 'med_trucks_reverse',
        'large_trucks_total', 'large_trucks_direct', 'large_trucks_reverse',
        'road_trains_total', 'road_trains_direct', 'road_trains_reverse',
        'buses_total', 'buses_direct', 'buses_reverse',
        'motos_total', 'motos_direct', 'motos_reverse',
        'speed_direct', 'speed_reverse',
        'load_direct', 'load_reverse'
    ]

    if not records:
        raise InputValidationError("В файле нет почасовых записей трафика.")

    df = pd.DataFrame(records, columns=col_names)

    # Очистка чисел: убираем неразрывные пробелы (\xa0), пробелы и запятые
    for col in col_names[2:]:
        if df[col].dtype == object:
            df[col] = (df[col].astype(str)
                       .str.replace('\xa0', '', regex=False)
                       .str.replace(' ', '', regex=False)
                       .str.replace(',', '.', regex=False))
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df
