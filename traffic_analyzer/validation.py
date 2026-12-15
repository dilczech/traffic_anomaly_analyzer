"""Validate the supported Excel format independently of an API framework."""
from contextlib import contextmanager
import os
from pathlib import Path
from stat import S_ISREG
from xml.parsers import expat
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from .models import InputLimits


class InputValidationError(ValueError):
    """Input is not a supported hourly traffic workbook."""


def reject_document_type(*_):
    raise InputValidationError("Объявления DTD в частях XLSX не поддерживаются.")


@contextmanager
def open_validated_xlsx(filepath: str | Path, limits: InputLimits | None = None):
    limits = limits or InputLimits()
    path = Path(filepath)
    if path.suffix.lower() != ".xlsx":
        raise InputValidationError("Поддерживается .xlsx. Файл .xls нужно сохранить как .xlsx.")
    if not path.is_file():
        raise InputValidationError(f"Файл не найден: {path}")
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not S_ISREG(info.st_mode):
            raise InputValidationError("Источник XLSX должен быть обычным файлом.")
        if info.st_size > limits.max_file_bytes:
            raise InputValidationError("XLSX превышает лимит размера файла.")
        validate_archive(stream, limits)
        stream.seek(0)
        yield stream


def validate_input_file(filepath: str | Path, limits: InputLimits | None = None) -> None:
    with open_validated_xlsx(filepath, limits):
        pass


def validate_archive(stream, limits):
    try:
        with ZipFile(stream) as archive:
            entries = archive.infolist()
            if len(entries) > limits.max_archive_entries:
                raise InputValidationError("XLSX превышает лимит количества частей архива.")
            if sum(entry.file_size for entry in entries) > limits.max_unpacked_bytes:
                raise InputValidationError("Распакованный XLSX превышает лимит размера.")
            names = {entry.filename for entry in entries}
            if len(names) != len(entries):
                raise InputValidationError("XLSX содержит повторяющиеся имена частей архива.")
            required = {"[Content_Types].xml", "xl/workbook.xml"}
            if not required.issubset(names):
                raise InputValidationError("Файл не содержит структуру книги Excel .xlsx.")
            for entry in entries:
                if entry.filename.lower().endswith((".xml", ".rels")):
                    parser = expat.ParserCreate(namespace_separator=" ")
                    parser.StartDoctypeDeclHandler = reject_document_type
                    with archive.open(entry) as part:
                        for chunk in iter(lambda: part.read(64 * 1024), b""):
                            parser.Parse(chunk, False)
                        parser.Parse(b"", True)
    except BadZipFile as exc:
        raise InputValidationError("Файл повреждён или не является .xlsx.") from exc
    except (EOFError, expat.ExpatError, NotImplementedError, RuntimeError, ZlibError) as exc:
        raise InputValidationError("Не удалось прочитать части архива XLSX.") from exc


def validate_worksheet(worksheet) -> None:
    if worksheet is None or not hasattr(worksheet, "iter_rows"):
        raise InputValidationError("В книге нет активного листа с данными.")
    # Column positions are part of the supported export contract.
    expected = {
        0: "Дата", 1: "Общая интенсивность автомобилей",
        4: "Легковые (до 6 м)", 7: "Малые груз. (6-9 м)",
        10: "Грузовые (9-13 м)", 13: "Груз. большие (13-22 м)",
        16: "Автопоезда (22-30 м)", 19: "Автобусы", 22: "Мотоциклы",
        25: "Скорость, км/ч", 27: "Загрузка, %",
    }

    def normalize(value):
        return " ".join(str(value or "").split()).casefold()

    for row in worksheet.iter_rows(min_row=1, max_row=20, max_col=29, values_only=True):
        if all(normalize(row[index]) == normalize(label) for index, label in expected.items()):
            return
    raise InputValidationError(
        "Не найдена поддерживаемая шапка почасового отчёта: дата, интенсивность, "
        "категории ТС, скорость и загрузка должны находиться в ожидаемых столбцах."
    )
