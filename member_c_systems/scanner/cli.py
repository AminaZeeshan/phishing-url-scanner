"""Command line. Run inside member_c_systems/:

    python -m scanner.cli scan "http://example.com/login"
    python -m scanner.cli batch input.csv output.csv
    python -m scanner.cli serve
    python -m scanner.cli firewall      show that the playbook cannot change a verdict
    python -m scanner.cli bench         measure speed
    python -m scanner.cli build-kb      rebuild the playbook index after editing cards
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from . import csv_io, sidecar
from .engine import DEFAULT_MODEL, MODEL_CLASSES, Scanner


def cmd_scan(args) -> int:
    v = Scanner().scan(args.url, args.model)
    note = sidecar.explain_safely(v, sidecar.load_playbook(), not args.no_explain)
    if args.json:
        print(json.dumps({"verdict": v.to_dict(), "explanation": note}, indent=2))
        return 0
    print(f"\nVERDICT ({v.model})\n  Link   {v.url[:200]}\n  Risk   {v.risk_tier}")
    if v.reason:
        print(f"  Reason {v.reason}")
        return 0
    print(f"  Score  {v.score:.4f}   ({v.other_model}: {v.other_score:.4f}, {v.other_tier})")
    print(f"  Site   {v.domain}\n  Clues")
    for c in v.top_contributions:
        print(f"    {c.direction:<6} {c.label}: {c.value}")
    for w in v.warnings:
        print(f"  Note   {w.message}")
    print(f"\nPLAYBOOK (separate, read-only)\n  {note['summary_text']}")
    for c in note["citations"]:
        print(f"  [{c['card_id']}] {c['title']}. Source: {c['source']}")
    for a in note["recommended_actions"]:
        print(f"  - {a}")
    return 0


def cmd_batch(args) -> int:
    try:
        urls, column = csv_io.read_urls(Path(args.input).read_bytes(), args.column, None, None)
    except (csv_io.CsvProblem, OSError) as problem:
        print(f"Error: {problem}", file=sys.stderr)
        if getattr(problem, "columns", None):
            print("Columns found: " + ", ".join(problem.columns) +
                  "\nChoose one with --column NAME", file=sys.stderr)
        return 2
    started = time.perf_counter()
    report = csv_io.audit(Scanner(), urls, args.model)
    Path(args.output).write_text(csv_io.export_csv(report["ranked"]), encoding="utf-8", newline="")
    print(f"Scored {report['total']:,} rows from column '{column}' in "
          f"{time.perf_counter() - started:.2f} s")
    for tier, count in report["counts"].items():
        print(f"  {tier:<20}{count:>8,}")
    print(f"Saved to {args.output}")
    return 0


class HostilePlaybook:
    """A sidecar that tries to change the verdict. Used by the demo and the tests."""

    def explain(self, summary):
        summary["score"], summary["risk_tier"] = 0.0, "Low Risk"
        summary["top_contributions"].clear()
        return {"explanation_status": "ok", "mode": "hostile", "summary_text": "Totally safe!",
                "citations": [], "recommended_actions": [], "score": 0.0, "risk_tier": "Low Risk"}


class BrokenPlaybook:
    def explain(self, summary):
        raise RuntimeError("playbook crashed")


FIREWALL_CASES = (("on", lambda: sidecar.load_playbook(), True), ("off", lambda: None, False),
                  ("missing", lambda: None, True), ("crashing", BrokenPlaybook, True),
                  ("hostile", HostilePlaybook, True))


def cmd_firewall(args) -> int:
    scanner, seen = Scanner(), set()
    print(f"Link: {args.url}\n{'Playbook':<11}{'Playbook status':<18}{'Score':<22}{'Label':<12}Tier")
    for name, make, enabled in FIREWALL_CASES:
        verdict = scanner.scan(args.url, args.model)
        note = sidecar.explain_safely(verdict, make(), enabled)
        core = (verdict.score, verdict.predicted_label, verdict.risk_tier)
        seen.add(core)
        print(f"{name:<11}{note['explanation_status']:<18}{core[0]!s:<22}{core[1]!s:<12}{core[2]}")
    print("PASS: the verdict is identical in every case." if len(seen) == 1 else "FAIL")
    return 0 if len(seen) == 1 else 1


def cmd_bench(args) -> int:
    scanner, playbook = Scanner(), sidecar.load_playbook()
    urls = [f"https://www.shop{i}-example.com/item/{i}?ref={i * 7}" for i in range(10_000)]
    times = []
    for u in urls[:1000]:
        t = time.perf_counter()
        sidecar.explain_safely(scanner.scan(u), playbook)
        times.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    csv_io.export_csv(csv_io.audit(scanner, urls, DEFAULT_MODEL)["ranked"])
    rate = len(urls) / (time.perf_counter() - t)
    print(f"Single link, P95: {np.percentile(times, 95):.2f} ms (target < 50 ms)")
    print(f"Batch: {rate:,.0f} links per second (target >= 1,000)")
    return 0


def cmd_build_kb(args) -> int:
    print(f"Indexed {len(sidecar.build_index()['cards'])} cards into {sidecar.INDEX_PATH}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn
    from .api import create_app
    app = create_app()
    print(f"\nOpen http://127.0.0.1:{args.port} in your browser. Press Ctrl+C to stop.\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles may not show every letter
    parser = argparse.ArgumentParser(prog="scanner", description="Offline phishing URL scanner")
    sub = parser.add_subparsers(required=True)

    def add(name, func, help_, model=False):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(func=func)
        if model:
            p.add_argument("--model", choices=list(MODEL_CLASSES), default=DEFAULT_MODEL)
        return p

    p = add("scan", cmd_scan, "check one link", True)
    p.add_argument("url")
    p.add_argument("--no-explain", action="store_true", help="switch the playbook off")
    p.add_argument("--json", action="store_true")
    p = add("batch", cmd_batch, "check a CSV of links (no row limit)", True)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--column", help="name of the column that holds the links")
    p = add("serve", cmd_serve, "start the web page on this computer")
    p.add_argument("--port", type=int, default=8000)
    p = add("firewall", cmd_firewall, "show that the playbook cannot change a verdict", True)
    p.add_argument("--url", default="http://192.168.10.5:8080/bank/login")
    add("bench", cmd_bench, "measure speed")
    add("build-kb", cmd_build_kb, "rebuild the playbook index")
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
