import csv
import io

import pytest

from scanner import csv_io
from scanner.csv_io import CsvProblem, read_urls


@pytest.mark.parametrize("header", ["url", "URL", "link", "Domain"])
def test_column_is_detected(header):
    assert read_urls(f"id,{header}\n1,a.com\n".encode()) == (["a.com"], header)


@pytest.mark.parametrize("data", [
    "url;n\na.com;1\n".encode(), "url\tn\na.com\t1\n".encode(), "\ufeffurl,n\r\na.com,1\r\n".encode("utf-8"),
    "url,n\na.com,1\n".encode("utf-16"), "url,n\na.com,caf\xe9\n".encode("cp1252")])
def test_delimiters_and_encodings(data):
    assert read_urls(data)[0] == ["a.com"]


def test_missing_column_lists_what_was_found():
    with pytest.raises(CsvProblem) as e:
        read_urls(b"id,address\n1,a.com\n")
    assert e.value.columns == ["id", "address"]
    assert read_urls(b"id,address\n1,a.com\n", "address")[0] == ["a.com"]


@pytest.mark.parametrize("data", [b"", b"  \n", b"url\n", b"PK\x03\x04zip", b"\x00\x01\x02", b"https://a.com\nhttps://b.com\n"])
def test_bad_files_are_refused(data):
    with pytest.raises(CsvProblem):
        read_urls(data)


def test_row_and_size_limits():
    rows = b"url\n" + b"a.com\n" * csv_io.MAX_ROWS
    assert len(read_urls(rows)[0]) == csv_io.MAX_ROWS
    with pytest.raises(CsvProblem, match="command line"):
        read_urls(rows + b"a.com\n")
    with pytest.raises(CsvProblem, match="10 MB"):
        read_urls(b"url\n" + b"a" * csv_io.MAX_BYTES)


def test_no_row_is_dropped(scanner):
    urls, _ = read_urls(b"id,url\n1,https://www.python.org\n2,\n3\n\n5,http://10.0.0.1/\n")
    report = csv_io.audit(scanner, urls, "mlp_v1")
    assert report["total"] == 5 == sum(report["counts"].values())
    assert sorted(row for row, _ in report["ranked"]) == [1, 2, 3, 4, 5]
    assert report["ranked"][0][0] == 5                      # riskiest first
    assert report["counts"]["Invalid"] == 3


@pytest.mark.parametrize("cell", ["=1+1", "+1", "-1", "@SUM(A1)", "\t=1", "\r=1", "  =1"])
def test_formulas_are_escaped(cell):
    assert csv_io.escape_cell(cell) == "'" + cell


def test_export_has_no_live_formula(scanner):
    urls = ['=HYPERLINK("http://evil.example","x")', "@evil.com", "https://www.python.org"]
    text = csv_io.export_csv(csv_io.audit(scanner, urls, "mlp_v1")["ranked"])
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"), newline="")))
    assert len(rows) == 4
    assert not any(cell.lstrip().startswith(("=", "+", "-", "@")) for row in rows for cell in row)
