#!/usr/bin/env python3
"""Compare duplicate route results between results_shome and the uhome results tree.

For every <experiment>/<seed>/res/<route>_res.json that exists in both trees
with different scores (DS = score_composed, RC = score_route, as in
tools/f2d_result_parser.py):

  * shome strictly higher in BOTH DS and RC -> move the shome route
    (res + err/out logs + viz/<route> + debug/<route>) into
    <shome>/<exp>/<seed>/removed/<route>[_N]/  (same layout as classify_results.py)
  * uhome higher (or mixed / tie)            -> nothing is touched

A table of all duplicates with differing scores is written to
<uhome>/duplicate_results.{md,csv}.

Moves only happen with --apply; without it the script is a dry run.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_results import find_unique_removed_dir  # noqa: E402

DEFAULT_SHOME = Path("/mnt/bapve/shome/wangyuhao/fail2drive/results")
DEFAULT_UHOME = Path("/mnt/pve/uhome/wangyuhao/fail2drive/results")


def read_scores(path: Path) -> tuple[float, float] | None:
    """(DS, RC) following tools/f2d_result_parser.py; None if unusable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    records = data.get("_checkpoint", {}).get("records") or []
    if not records:
        return None
    record = records[0]
    if record.get("status") == "Failed - Agent couldn't be set up":
        return None
    scores = record.get("scores", {}) or {}
    ds, rc = scores.get("score_composed"), scores.get("score_route")
    if ds is None or rc is None:
        return None
    return float(ds), float(rc)


def move_route(base_dir: Path, route: str, apply: bool) -> None:
    """Move <route> artifacts into base_dir/removed/<route>[_N]/ (classify_results.py layout).

    Only looks at the fixed locations (no recursive search, which is very slow on viz/).
    """
    items: list[tuple[Path, str]] = []
    for sub, name in [("res", f"{route}_res.json"), ("err", f"{route}_err.log"),
                      ("out", f"{route}_out.log"), ("err", f"{route}_slurm.err"),
                      ("out", f"{route}_slurm.out")]:
        p = base_dir / sub / name
        if p.is_file():
            items.append((p, name))
    for sub in ("viz", "debug"):
        p = base_dir / sub / route
        if p.is_dir():
            items.append((p, sub))

    target = find_unique_removed_dir(base_dir / "removed", route)
    rel = lambda p: p.relative_to(base_dir)  # noqa: E731
    if not apply:
        print(f"[Dry-run] {base_dir} '{route}' -> {rel(target)}/: "
              + ", ".join(str(rel(p)) for p, _ in items))
        return
    target.mkdir(parents=True, exist_ok=True)
    for p, name in items:
        shutil.move(str(p), str(target / name))
    print(f"[Remove] {base_dir} '{route}' -> {rel(target)}/ ({', '.join(n for _, n in items)})")


def fmt(x: float | None) -> str:
    return "N/A" if x is None else f"{x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shome", type=Path, default=DEFAULT_SHOME)
    ap.add_argument("--uhome", type=Path, default=DEFAULT_UHOME)
    ap.add_argument("--table", type=Path, default=None,
                    help="Output table path without extension (default: <uhome>/duplicate_results)")
    ap.add_argument("--apply", action="store_true", help="Actually move files (default: dry run)")
    args = ap.parse_args()

    shome, uhome = args.shome.resolve(), args.uhome.resolve()
    table_base = args.table or (uhome / "duplicate_results")

    rows = []
    to_move: list[tuple[Path, str]] = []
    n_dup = 0

    for u_res in sorted(uhome.glob("*/*/res")):
        seed_dir = u_res.parent
        exp, seed = seed_dir.parent.name, seed_dir.name
        s_base = shome / exp / seed
        s_res = s_base / "res"
        if not s_res.is_dir():
            continue
        for u_file in sorted(u_res.glob("*_res.json")):
            s_file = s_res / u_file.name
            if not s_file.is_file():
                continue
            n_dup += 1
            route = u_file.name.removesuffix("_res.json")
            s_sc, u_sc = read_scores(s_file), read_scores(u_file)
            if s_sc == u_sc:
                continue  # identical scores (or both unreadable) -> not listed

            if s_sc is not None and u_sc is not None:
                if s_sc[0] > u_sc[0] and s_sc[1] > u_sc[1]:
                    higher = "shome"
                elif u_sc[0] > s_sc[0] and u_sc[1] > s_sc[1]:
                    higher = "uhome"
                else:
                    higher = "mixed"
            elif s_sc is not None:
                higher = "shome (uhome unreadable)"
            else:
                higher = "uhome (shome unreadable)"

            action = "move shome -> removed" if higher == "shome" else "none"
            if higher == "shome":
                to_move.append((s_base, route))

            rows.append({
                "experiment": exp, "seed": seed, "route_id": route,
                "shome_DS": fmt(s_sc and s_sc[0]), "shome_RC": fmt(s_sc and s_sc[1]),
                "uhome_DS": fmt(u_sc and u_sc[0]), "uhome_RC": fmt(u_sc and u_sc[1]),
                "higher": higher, "action": action,
            })

    # ---- write table ----
    cols = ["experiment", "seed", "route_id", "shome_DS", "shome_RC",
            "uhome_DS", "uhome_RC", "higher", "action"]
    with open(f"{table_base}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    counts = {}
    for r in rows:
        counts[r["higher"]] = counts.get(r["higher"], 0) + 1
    with open(f"{table_base}.md", "w", encoding="utf-8") as f:
        f.write("# Duplicate results with different scores (shome vs uhome)\n\n")
        f.write(f"- shome: `{shome}`\n- uhome: `{uhome}`\n")
        f.write("- DS = score_composed, RC = score_route (records[0].scores)\n")
        f.write("- `higher` requires BOTH DS and RC strictly higher; otherwise `mixed`\n\n")
        f.write(f"Duplicated routes: {n_dup}, with different scores: {len(rows)} "
                f"({', '.join(f'{k}: {v}' for k, v in sorted(counts.items()))})\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")

    print(f"Duplicated routes: {n_dup}; differing scores: {len(rows)}; {counts}")
    print(f"Table written to {table_base}.md / .csv")

    # ---- move ----
    if not to_move:
        print("Nothing to move.")
        return
    print(f"--- {'Moving' if args.apply else '[Dry-run] would move'} {len(to_move)} shome routes ---")
    for base_dir, route in to_move:
        move_route(base_dir, route, args.apply)
    if not args.apply:
        print("Dry run only. Re-run with --apply to move files.")


if __name__ == "__main__":
    main()
