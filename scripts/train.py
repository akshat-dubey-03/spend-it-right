"""Train, test and build the app's catalog.

    python scripts/train.py --data data/INvideos.csv --source "where the file came from"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spendit import data, evaluate, features  # noqa: E402
from spendit.catalog import build_catalog  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="trending CSV (or .zip), or the collector's CSV")
    parser.add_argument("--source", required=True, help="where the data came from and its licence")
    parser.add_argument("--out", default=str(ROOT), help="folder that receives artifacts/ and reports/")
    args = parser.parse_args()

    posts, kind = data.load(args.data)
    table = features.build(posts)
    print(f"{len(posts):,} posts, {posts['creator'].nunique():,} creators ({kind}); "
          f"{len(table):,} posts have enough history")
    report, model, as_of = evaluate.run(posts, table)
    report["data"] = {"source": args.source, "kind": kind, "posts": len(posts),
                      "creators": int(posts["creator"].nunique()),
                      "first": posts["published_at"].min().date().isoformat(),
                      "last": posts["published_at"].max().date().isoformat()}
    catalog = build_catalog(posts, model, as_of)
    catalog["source"] = args.source

    out = Path(args.out)
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "artifacts" / "catalog.json").write_text(json.dumps(catalog, separators=(",", ":")))
    (out / "reports" / "results.json").write_text(json.dumps(report, indent=2))
    (out / "reports" / "RESULTS.md").write_text(evaluate.to_markdown(report, args.source))
    print(f"{len(catalog['creators'])} creators in the catalog. Results: {out / 'reports' / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
