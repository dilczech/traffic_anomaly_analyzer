"""Report contracts: units, relevant columns, missing data and styling."""
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import openpyxl
import pandas as pd

from traffic_analyzer.events import TrafficEvent, event_frame
from traffic_analyzer.models import SourceIssue
from traffic_analyzer.palette import EXCEL_PALETTE
from traffic_analyzer.priorities import CHECK, NO_SPEED_MATCH, annotate_speed_evidence
from traffic_analyzer.report_views import (
    MISSING, display_missing, first_review_view, quality_view, traffic_view, monthly_events_view, regime_view,
)
from traffic_analyzer.reporting import export_anomalies_to_excel


def event(**overrides):
    values=dict(section="test",start=pd.Timestamp("2020-01-01"),end=pd.Timestamp("2020-01-01"),
                category="Трафик",kind="Часовой спад интенсивности",value=100.,expected=200.)
    values.update(overrides)
    return TrafficEvent(**values)


class ReportViewsTests(unittest.TestCase):
    def test_quality_has_no_unused_statistical_columns(self):
        frame=quality_view(event_frame([event(category="Качество данных",value=4)]))
        self.assertEqual(frame["Затронуто часов"].tolist(),[4])
        self.assertTrue({"Норма","Отклонение (%)","Робастный Z","Опорных дней","Опорных лет","Дата"}.isdisjoint(frame.columns))

    def test_month_quality_expresses_shortfall_in_percentage_points(self):
        frame=monthly_events_view(event_frame([event(category="Качество данных",kind="Неполный или непригодный месяц",scope="Месяц",value=34.6,expected=95)]))
        self.assertAlmostEqual(frame.iloc[0]["Недостаёт (п.п.)"],60.4)
        self.assertTrue({"Робастный Z","Опорных дней","Опорных лет"}.isdisjoint(frame.columns))

    def test_month_yoy_adds_reference_years_only_for_actual_comparisons(self):
        frame=monthly_events_view(event_frame([event(scope="Месяц",reference_years=2)]))
        self.assertEqual(frame["Опорных лет"].tolist(),[2])
        self.assertNotIn("Опорных дней",frame)
        self.assertNotIn("Робастный Z",frame)

    def test_mixed_months_keep_comparison_basis_and_signed_deviation(self):
        frame=monthly_events_view(event_frame([
            event(category="Качество данных",scope="Месяц",value=50,expected=95),
            event(scope="Месяц",reference_years=1),
        ]))
        self.assertEqual(set(frame["Основание сравнения"]),{"Порог пригодности","Другие годы"})
        self.assertIn("Опорных лет",frame)

    def test_speed_deviation_has_physical_units(self):
        frame=traffic_view(event_frame([event(metric="speed_direct",value=40,expected=80,score=5)]))
        self.assertEqual(frame.iloc[0]["Отклонение"],-40)
        self.assertEqual(frame.iloc[0]["Единица отклонения"],"км/ч")

    def test_volume_and_share_use_different_units(self):
        frame=traffic_view(event_frame([event(),event(metric="heavy_share",value=45,expected=50)]))
        self.assertEqual(frame["Отклонение"].tolist(),[-50.,-5.])
        self.assertEqual(frame["Единица отклонения"].tolist(),["%","п.п."])

    def test_correlation_has_no_percent_deviation(self):
        frame=traffic_view(event_frame([event(kind="Нетипичная форма суточного профиля",value=.651,expected=.7)]))
        self.assertTrue(pd.isna(frame.iloc[0]["Отклонение"]))
        self.assertEqual(frame.iloc[0]["Основание сравнения"],"Порог корреляции")

    def test_dash_does_not_change_zeros_or_analysis_frame(self):
        source=pd.DataFrame({"value":[0.,float("nan"),2.]})
        view=display_missing(source)
        self.assertEqual(view.value.tolist(),[0.,MISSING,2.])
        self.assertTrue(pd.isna(source.value.iloc[1]))
        self.assertEqual(display_missing(pd.DataFrame({"text":["","  ","ok"]})).text.tolist(),[MISSING,MISSING,"ok"])

    def test_regime_duration_and_relevant_fields(self):
        frame=regime_view(event_frame([event(scope="Период",end=pd.Timestamp("2020-01-07 23:00"))]))
        self.assertEqual(frame.iloc[0]["Длительность, дней"],7)
        self.assertNotIn("Робастный Z",frame)
        self.assertNotIn("Опорных лет",frame)

    def test_first_review_merges_consecutive_hours_preserving_direction_details(self):
        day = pd.Timestamp("2020-01-01")
        hours = [day + pd.Timedelta(hours=h) for h in range(24)]
        signals = [
            event(start=hours[7], end=hours[8], value=120),
            event(start=hours[8], end=hours[8], value=30, expected=100,
                  metric="vol_direct", direction="Прямое", score=5.1, reference_days=8),
            event(start=hours[9], end=hours[9], value=50, expected=100,
                  metric="vol_reverse", direction="Обратное"),
            event(start=hours[11], end=hours[11], value=20),
            event(start=hours[13], end=hours[13], value=0),
        ]
        frame = annotate_speed_evidence(event_frame(signals + [
            event(start=hours[11], end=hours[11], kind="Нетипично низкая скорость",
                  metric="speed_direct", direction="Прямое"),
        ]))
        view = first_review_view(frame[frame["Тип аномалии"].eq("Часовой спад интенсивности")])
        self.assertEqual(view["Начало"].tolist(), [hours[11], hours[7], hours[13]])
        self.assertEqual(view["Часов"].tolist(), [1, 3, 1])
        self.assertEqual(view["Наибольший спад (%)"].tolist(), [-90, -70, -100])
        self.assertIn("Прямое 11:00–11:59", view.iloc[0]["Сигнал скорости"])
        details = view.iloc[1]["Детали по направлениям"]
        self.assertIn("Общий поток 07:00–08:59 · 120 / 200 авт.", details)
        self.assertIn("Прямое 08:00–08:59 · 30 / 100 авт. · -70,0% · Z 5,10 · 8 опорных дней", details)
        self.assertIn("Обратное 09:00–09:59 · 50 / 100 авт.", details)

    def test_export_styles_grouped_first_review_and_retains_zero(self):
        frame = annotate_speed_evidence(event_frame([
            event(section="a", value=0),
            event(section="b", value=30),
            event(section="b", kind="Нетипично низкая скорость", metric="speed_direct",
                  direction="Прямое", value=40, expected=80),
            event(section="a", kind="Часовой всплеск интенсивности", value=350, severity="Высокий"),
        ]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"styled.xlsx"
            export_anomalies_to_excel(frame,event_frame([]),path)
            with ZipFile(path) as archive:
                sheet_xml = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
                for address, timestamp in [("B5", "01.01.2020 00:00"),
                                           ("C5", "01.01.2020 00:59")]:
                    cell = sheet_xml.find(f".//{{*}}c[@r='{address}']")
                    self.assertEqual(cell.get("t"), "inlineStr")
                    self.assertEqual(cell.findtext("{*}is/{*}t"), timestamp)
            book=openpyxl.load_workbook(path)
            try:
                sheet = book["Первая проверка"]
                headers={cell.value:cell.column for cell in sheet[4]}
                self.assertEqual(book.active.title, sheet.title)
                self.assertEqual(headers["Сигнал скорости"], 6)
                self.assertEqual(sheet["A1"].value, sheet.title)
                self.assertIn("Со снижением скорости: 1", sheet["B1"].value)
                self.assertIn("Резкие часовые спады", sheet["B2"].value)
                self.assertEqual(sheet.auto_filter.ref, "A4:G6")
                self.assertEqual(sheet.freeze_panes, "B5")
                self.assertEqual(sheet.print_title_rows, "$4:$4")
                self.assertEqual(sheet["A5"].value, "b")
                self.assertIn("Прямое", sheet["F5"].value)
                self.assertEqual(sheet["F6"].value, NO_SPEED_MATCH)
                self.assertEqual(sheet["E6"].value, -100)
                self.assertIn("0 / 200 авт.", sheet["G6"].value)
                self.assertEqual(sheet["A4"].fill.fgColor.rgb[-6:],EXCEL_PALETTE["header"].lstrip("#"))
                self.assertEqual(sheet["A4"].font.color.rgb[-6:],EXCEL_PALETTE["header_text"].lstrip("#"))
                self.assertNotEqual(sheet["A5"].fill.fgColor.rgb,sheet["A6"].fill.fgColor.rgb)
                self.assertEqual(sheet["F5"].fill.fgColor.rgb[-6:],EXCEL_PALETTE["high_priority"].lstrip("#"))
                self.assertEqual(sheet.cell(5,headers["Начало"]).value, "01.01.2020 00:00")
                self.assertEqual(sheet.cell(5,headers["Начало"]).number_format, "@")
                self.assertEqual(book.sheetnames[-1],"Легенда")
                self.assertFalse(any(cell.value is None for row in sheet.iter_rows(min_row=4) for cell in row))
                ordinary = book["Аномалии трафика"]
                self.assertEqual(ordinary["B5"].value, CHECK)
                self.assertEqual(ordinary["B6"].value, CHECK)
                self.assertEqual(ordinary.max_row, 6)
                rules = list(ordinary.conditional_formatting)
                self.assertEqual(len(rules), 1)
                self.assertEqual(str(rules[0].sqref), "B5:B6")
                self.assertEqual(len(ordinary.conditional_formatting[rules[0]]), 2)
            finally:
                book.close()

    def test_legacy_empty_export_is_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"empty.xlsx"
            export_anomalies_to_excel(pd.DataFrame(),pd.DataFrame(),path)
            book=openpyxl.load_workbook(path,read_only=True)
            try:
                sheet = book["Качество данных"]
                self.assertEqual(sheet["A1"].value, "Качество данных")
                self.assertIn("пропуски", sheet["A2"].value)
                self.assertEqual(sheet["A4"].value, "Статус")
                self.assertIn("срабатываний нет", sheet["A5"].value)
                self.assertIn("Резких часовых спадов", book["Первая проверка"]["A5"].value)
            finally:
                book.close()

    def test_export_limits_decimal_digits_in_stored_values(self):
        frame = event_frame([
            event(value=231, expected=1000),
            event(kind="Нетипично низкая скорость", metric="speed_direct",
                  value=40.123456, expected=83.987654, score=4.123456),
            event(kind="Нетипичная форма суточного профиля", value=.653789, expected=.7),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "precision.xlsx"
            export_anomalies_to_excel(frame, event_frame([]), path)
            with ZipFile(path) as archive:
                sheet_xml = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
                cell = sheet_xml.find(".//{*}c[@r='E5']")
                self.assertEqual(cell.get("t"), "n")
                self.assertEqual(cell.findtext("{*}v"), "-76.9")
            workbook = openpyxl.load_workbook(path, data_only=True)
            try:
                sheet = workbook["Первая проверка"]
                self.assertEqual(sheet["E5"].value, -76.9)
                self.assertEqual(sheet["E5"].data_type, "n")
                sheet = workbook["Аномалии трафика"]
                headers = {cell.value: cell.column for cell in sheet[4]}
                rows = {sheet.cell(row, headers["Тип аномалии"]).value: row
                        for row in range(5, sheet.max_row + 1)}
                speed = rows["Нетипично низкая скорость"]
                self.assertEqual(sheet.cell(speed, headers["Факт"]).value, 40.1)
                self.assertEqual(sheet.cell(speed, headers["Робастный Z"]).value, 4.12)
                profile = rows["Нетипичная форма суточного профиля"]
                self.assertEqual(sheet.cell(profile, headers["Факт"]).value, .654)
            finally:
                workbook.close()
        self.assertIn(40.123456, frame["Факт"].tolist())

    def test_external_text_remains_literal_in_written_cells(self):
        frame = event_frame([event(section="=1")])
        issue = SourceIssue("sample.xlsx", "#N/A")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "literal.xlsx"
            export_anomalies_to_excel(frame, event_frame([]), path, source_issues=[issue])
            book = openpyxl.load_workbook(path)
            try:
                self.assertEqual(book["Первая проверка"]["A5"].value, "=1")
                self.assertEqual(book["Первая проверка"]["A5"].data_type, "s")
                self.assertEqual(book["Ошибки источников"]["B5"].data_type, "s")
            finally:
                book.close()


if __name__=="__main__":
    unittest.main()
