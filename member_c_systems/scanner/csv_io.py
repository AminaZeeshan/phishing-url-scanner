"""Batch CSV: safe reading, scoring in one NumPy batch, ranking, and safe export."""
from collections import OrderedDict
import csv
import io

from .engine import HIGH, INVALID, LOW, MEDIUM, Scanner, readable

MAX_ROWS = 10_000
MAX_BYTES = 10 * 1024 * 1024
URL_COLUMNS = ("url", "urls", "link", "links", "domain", "website")
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r", "\n")
EXPORT_COLUMNS = ("row", "url", "status", "risk_tier", "score", "predicted_label", "domain",
                  "top_clues", "warnings", "reason", "model")


class CsvProblem(ValueError):
    """A problem the user can fix. Carries the columns found, when known."""

    def __init__(self, message: str, columns: list[str] | None = None):
        super().__init__(message)
        self.columns = columns or []


def decode(data: bytes) -> str:
    if data.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0", b"%PDF")):
        raise CsvProblem("This is not a CSV file. In Excel use File > Save As > CSV UTF-8.")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise CsvProblem("The text encoding could not be read. Save the file as CSV UTF-8.")
    if "\x00" in text:
        raise CsvProblem("This looks like a binary file, not a CSV.")
    return text


def read_urls(data: bytes, column: str | None = None, max_rows: int | None = MAX_ROWS,
              max_bytes: int | None = MAX_BYTES) -> tuple[list[str], str]:
    """Return every data row's URL (blank rows included) and the column that was used."""
    if max_bytes is not None and len(data) > max_bytes:
        raise CsvProblem("The file is larger than 10 MB. Use the command line for big files: "
                         "python -m scanner.cli batch input.csv output.csv")
    if not data.strip():
        raise CsvProblem("The file is empty.")
    text = decode(data)
    first_line = text.lstrip("\r\n").split("\n", 1)[0]
    delimiter = max(",;\t", key=first_line.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    urls = []
    try:
        header = next((row for row in reader if any(cell.strip() for cell in row)), [])
        names = [readable(cell.strip()) for cell in header]
        position = _find_column(names, column)
        for row in reader:
            if max_rows is not None and len(urls) >= max_rows:
                raise CsvProblem(f"The file has more than {max_rows:,} rows. Use the command line "
                                 "for big files: python -m scanner.cli batch input.csv output.csv")
            urls.append(row[position] if position < len(row) else "")
    except csv.Error as error:
        raise CsvProblem(f"The CSV is damaged near line {reader.line_num}: {error}.") from None
    if not urls:
        raise CsvProblem("The file has a header but no rows.", names)
    return urls, names[position]


def _find_column(names: list[str], wanted: str | None) -> int:
    if wanted:
        if wanted in names:
            return names.index(wanted)
        raise CsvProblem(f"There is no column named '{wanted}'.", names)
    lowered = [n.lower() for n in names]
    for candidate in URL_COLUMNS:
        if candidate in lowered:
            return lowered.index(candidate)
    if any("://" in n for n in names):
        raise CsvProblem("The first row is a link, not a header. Add a first row that says: url")
    raise CsvProblem("No link column was found. Choose which column holds the links.", names)


def audit(scanner: Scanner, urls: list[str], model: str) -> dict:
    """Score all rows together. Output has exactly one result per input row."""
    verdicts = scanner.scan_many(urls, model)
    counts = {tier: 0 for tier in (HIGH, MEDIUM, LOW, INVALID)}
    domains: OrderedDict[str, dict] = OrderedDict()
    for v in verdicts:
        counts[v.risk_tier] += 1
        if v.score is None:
            continue
        d = domains.setdefault(v.domain, {"domain": v.domain, "links": 0, "high_risk": 0,
                                          "max_score": 0.0})
        d["links"] += 1
        d["high_risk"] += v.risk_tier == HIGH
        d["max_score"] = max(d["max_score"], v.score)
    ranked = sorted(domains.values(),
                    key=lambda d: (-d["high_risk"], -d["max_score"], d["domain"]))
    order = sorted(range(len(verdicts)),
                   key=lambda i: (verdicts[i].score is None, -(verdicts[i].score or 0.0), i))
    return {"total": len(verdicts), "counts": counts,
            "top_domains": [d for d in ranked if d["high_risk"]][:10],
            "ranked": [(i + 1, verdicts[i]) for i in order]}


def escape_cell(value) -> str:
    """Stop spreadsheets from running a cell as a formula (CSV injection)."""
    text = "" if value is None else str(value)
    return "'" + text if text.lstrip(" ").startswith(FORMULA_STARTS) else text


def export_csv(ranked) -> str:
    out = io.StringIO(newline="")
    writer = csv.writer(out, quoting=csv.QUOTE_ALL)
    writer.writerow(EXPORT_COLUMNS)
    for row, v in ranked:
        clues = "; ".join(f"{c.label}: {c.value} ({c.direction} risk)" for c in v.top_contributions)
        writer.writerow([escape_cell(x) for x in (
            row, v.url, v.status, v.risk_tier, None if v.score is None else f"{v.score:.6f}",
            v.predicted_label, v.domain, clues, "; ".join(w.code for w in v.warnings),
            v.reason, v.model)])
    return "\ufeff" + out.getvalue()  # the BOM lets Excel read non-English text
