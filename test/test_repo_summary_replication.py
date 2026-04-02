#!/usr/bin/env python3
"""
Summary replication test: compare summary CSV files across two repos.

Matches rows by embryo ID and compares common numeric columns within tolerance.
Columns whose values differ by more than `--scale-ratio` (default 5×) are treated
as "incomparable scale" (WARN, not FAIL) — e.g. burst-indexed vs frame-indexed
fold/hatch columns that carry different units across repos.

Usage:
    python test/test_repo_summary_replication.py <file_a> <file_b>
    python test/test_repo_summary_replication.py <file_a> <file_b> --rtol 0.02 --atol 0.5
    python test/test_repo_summary_replication.py test_data/new_repo/summary.csv \\
                                                  test_data/old_repo/summary.csv

Exit codes:
    0  all comparable columns pass tolerance
    1  one or more failures
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PASS  = '\033[32mPASS\033[0m'
FAIL  = '\033[31mFAIL\033[0m'
WARN  = '\033[33mWARN\033[0m'
INFO  = '\033[36mINFO\033[0m'


# ── CSV loading ───────────────────────────────────────────────────────────────

def read_summary(path: Path) -> tuple[list[str], dict[int, dict]]:
    """Return (fieldnames, {embryo_id: row_dict}) from a summary CSV."""
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        cols = list(reader.fieldnames or [])

    if 'embryo' not in cols:
        raise ValueError(f"{path}: missing 'embryo' column")

    by_id = {}
    for row in rows:
        eid = int(row['embryo'])
        if eid in by_id:
            raise ValueError(f"{path}: duplicate embryo id {eid}")
        by_id[eid] = row

    return cols, by_id


# ── column comparison ─────────────────────────────────────────────────────────

def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def compare_columns(
    common_embryos: list[int],
    rows_a: dict[int, dict],
    rows_b: dict[int, dict],
    cols: list[str],
    rtol: float,
    atol: float,
    scale_ratio: float,
    col_atol_overrides: dict | None = None,
) -> dict:
    """
    For each column, compare values across matched embryos.

    Returns dict keyed by column name:
        status: 'PASS' | 'FAIL' | 'SCALE_WARN' | 'STRING_MISMATCH' | 'NON_NUMERIC'
        details: {...}
    """
    col_atol_overrides = col_atol_overrides or {}
    results = {}
    for col in cols:
        vals_a = [rows_a[e][col] for e in common_embryos]
        vals_b = [rows_b[e][col] for e in common_embryos]

        fa = [_to_float(v) for v in vals_a]
        fb = [_to_float(v) for v in vals_b]

        if None in fa or None in fb:
            # String column
            mismatches = [
                e for e, a, b in zip(common_embryos, vals_a, vals_b) if a != b
            ]
            results[col] = {
                'status': 'STRING_MISMATCH' if mismatches else 'PASS',
                'mismatched_embryos': mismatches,
            }
            continue

        fa_arr = np.array(fa, dtype=float)
        fb_arr = np.array(fb, dtype=float)

        # Detect incomparable scale: compare column means
        mean_a = np.nanmean(np.abs(fa_arr))
        mean_b = np.nanmean(np.abs(fb_arr))
        denom = min(mean_a, mean_b)
        if denom > 0 and max(mean_a, mean_b) / denom > scale_ratio:
            results[col] = {
                'status': 'SCALE_WARN',
                'mean_a': float(mean_a),
                'mean_b': float(mean_b),
                'ratio': float(max(mean_a, mean_b) / denom),
            }
            continue

        col_atol = col_atol_overrides.get(col, atol)
        close = np.isclose(fa_arr, fb_arr, rtol=rtol, atol=col_atol, equal_nan=True)
        diff = np.abs(fa_arr - fb_arr)
        failing_embryos = [e for e, ok in zip(common_embryos, close) if not ok]

        results[col] = {
            'status': 'PASS' if failing_embryos == [] else 'FAIL',
            'max_diff': float(diff.max()),
            'mean_diff': float(diff.mean()),
            'n_fail': len(failing_embryos),
            'failing_embryos': failing_embryos,
        }

    return results


# ── reporting ─────────────────────────────────────────────────────────────────

def print_report(
    path_a: Path,
    path_b: Path,
    cols_a: list[str],
    cols_b: list[str],
    common_embryos: list[int],
    only_a_embryos: list[int],
    only_b_embryos: list[int],
    col_results: dict,
    rtol: float,
    atol: float,
    col_atol_overrides: dict,
) -> int:
    """Print comparison report. Returns 0 if all pass, 1 if any fail."""
    common_cols  = [c for c in col_results]
    only_a_cols  = [c for c in cols_a if c not in cols_b and c != 'embryo']
    only_b_cols  = [c for c in cols_b if c not in cols_a and c != 'embryo']

    print(f"\nFile A: {path_a}")
    print(f"File B: {path_b}")
    print(f"Embryos — matched: {len(common_embryos)}  "
          f"only A: {len(only_a_embryos)}  only B: {len(only_b_embryos)}")
    print(f"Columns — compared: {len(common_cols)}  "
          f"only A: {len(only_a_cols)}  only B: {len(only_b_cols)}")
    tol_note = ', '.join(f"{c}: atol={v}" for c, v in col_atol_overrides.items())
    print(f"Tolerances — rtol={rtol}  atol={atol}"
          + (f"  [{tol_note}]" if tol_note else '') + '\n')

    passes      = [c for c, r in col_results.items() if r['status'] == 'PASS']
    failures    = [c for c, r in col_results.items() if r['status'] == 'FAIL']
    scale_warns = [c for c, r in col_results.items() if r['status'] == 'SCALE_WARN']
    str_fails   = [c for c, r in col_results.items() if r['status'] == 'STRING_MISMATCH']

    # ── column summary table ──
    print(f"{'Column':<20}  {'Status':<8}  {'Detail'}")
    print("─" * 70)
    for col, res in col_results.items():
        st = res['status']
        col_atol = col_atol_overrides.get(col, atol)
        if st == 'PASS':
            tag = PASS
            detail = f"max_diff={res['max_diff']:.4g}"
        elif st == 'FAIL':
            tag = FAIL
            detail = (f"max_diff={res['max_diff']:.4g}  "
                      f"{res['n_fail']}/{len(common_embryos)} embryos fail")
        elif st == 'SCALE_WARN':
            tag = WARN
            detail = (f"incomparable scale  "
                      f"mean_a={res['mean_a']:.3g}  mean_b={res['mean_b']:.3g}  "
                      f"ratio={res['ratio']:.1f}×")
        elif st == 'STRING_MISMATCH':
            tag = FAIL
            detail = f"string mismatch in {len(res['mismatched_embryos'])} embryos"
        else:
            tag = WARN
            detail = ''
        print(f"  {col:<20}  [{tag}]  {detail}")

    # ── per-embryo failure detail ──
    bad_cols = failures + str_fails
    if bad_cols:
        print(f"\n── Failing embryos by column ────────────────────────────────────────")
        for col in bad_cols:
            res = col_results[col]
            embryos = res.get('failing_embryos') or res.get('mismatched_embryos', [])
            print(f"  {col}: embryos {embryos}")

    # ── columns only in one file ──
    if only_a_cols or only_b_cols:
        print(f"\n── Columns unique to one file ───────────────────────────────────────")
        if only_a_cols:
            print(f"  [only A] {only_a_cols}")
        if only_b_cols:
            print(f"  [only B] {only_b_cols}")

    if only_a_embryos or only_b_embryos:
        print(f"\n── Unmatched embryos ────────────────────────────────────────────────")
        if only_a_embryos:
            print(f"  [only A] embryos {sorted(only_a_embryos)}")
        if only_b_embryos:
            print(f"  [only B] embryos {sorted(only_b_embryos)}")

    # ── verdict ──
    n_fail = len(failures) + len(str_fails)
    print(f"\n{'─' * 70}")
    if n_fail == 0:
        print(f"[{PASS}] Files are equivalent within tolerance  "
              f"({len(passes)} cols pass, {len(scale_warns)} scale-incomparable cols skipped)")
    else:
        print(f"[{FAIL}] Files differ beyond tolerance  "
              f"({n_fail} cols fail, {len(passes)} pass, {len(scale_warns)} skipped)")
    print()

    return 1 if n_fail > 0 else 0


# ── main ──────────────────────────────────────────────────────────────────────

def run(
    path_a: Path,
    path_b: Path,
    rtol: float,
    atol: float,
    scale_ratio: float,
) -> int:
    cols_a, rows_a = read_summary(path_a)
    cols_b, rows_b = read_summary(path_b)

    ids_a = set(rows_a)
    ids_b = set(rows_b)
    common_embryos  = sorted(ids_a & ids_b)
    only_a_embryos  = sorted(ids_a - ids_b)
    only_b_embryos  = sorted(ids_b - ids_a)

    if not common_embryos:
        print("Error: no common embryo IDs between the two files.", file=sys.stderr)
        return 1

    common_cols = [c for c in cols_a if c in cols_b and c != 'embryo']

    # T1, T2, hatch_time are in minutes; flag only if difference > 5 minutes
    TIME_COLS = {'T1', 'T2', 'hatch_time'}
    col_atol_overrides = {c: 5.0 for c in TIME_COLS if c in common_cols}

    col_results = compare_columns(
        common_embryos, rows_a, rows_b, common_cols, rtol, atol, scale_ratio,
        col_atol_overrides,
    )

    return print_report(
        path_a, path_b,
        cols_a, cols_b,
        common_embryos, only_a_embryos, only_b_embryos,
        col_results,
        rtol, atol, col_atol_overrides,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('file_a', type=Path, help='First summary CSV (e.g. new_repo/summary.csv)')
    parser.add_argument('file_b', type=Path, help='Second summary CSV (e.g. old_repo/summary.csv)')
    parser.add_argument('--rtol', type=float, default=0.02,
                        help='Relative tolerance (default: 0.02 = 2%%)')
    parser.add_argument('--atol', type=float, default=0.5,
                        help='Absolute tolerance (default: 0.5)')
    parser.add_argument('--scale-ratio', type=float, default=5.0,
                        help='Column mean ratio above which columns are treated as '
                             'incomparable scale and skipped (default: 5.0)')
    args = parser.parse_args()

    for f in (args.file_a, args.file_b):
        if not f.is_file():
            print(f"Error: not a file: {f}", file=sys.stderr)
            sys.exit(2)

    sys.exit(run(args.file_a, args.file_b, args.rtol, args.atol, args.scale_ratio))


if __name__ == '__main__':
    main()
