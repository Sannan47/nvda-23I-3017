"""Extract, normalise and validate the NVDA bars from the multi-ticker development CSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.data import REQUIRED_COLUMNS, load_bars_csv, validate_bars


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--until", default=None, help="inclusive last date YYYY-MM-DD")
    ap.add_argument("--symbol", default="NVDA")
    args = ap.parse_args(argv)

    df = load_bars_csv(args.source, args.symbol)
    if args.until:
        df = df[df["date"] <= args.until]
    report = validate_bars(df.to_dict("records"))
    if not report.ok:
        print(f"validation failed: {report.summary()} first invalid: {report.invalid[:3]}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.valid[REQUIRED_COLUMNS].to_csv(out, index=False, lineterminator="\n")
    print(f"wrote {out}: {len(report.valid)} rows {report.valid.date.iloc[0]}..{report.valid.date.iloc[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
