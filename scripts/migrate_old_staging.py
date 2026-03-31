"""
Migrate staging data from old summary.csv format to new fold_stage.csv and hatch_index.csv.

For each dataset in the backlog CSV:
  - Reads fold/hatch from root/acquisition_dir/summary.csv
  - Updates corr_t_fold_burst in root/scope/strain/data_dir/processing/fold_stage.csv
    (fold // 21 converts frame index to burst index)
  - Updates corr_hatch_index in root/scope/strain/data_dir/processing/hatch_index.csv
"""

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path("/home/brittinc/bigd1/emotility/data")
BURST_SIZE = 21


def migrate_row(row: pd.Series, root: Path) -> dict:
    old_data_dir = row["old_data_dir"]
    scope = row["scope"]
    strain = row["strain"]
    data_dir = row["data_dir"]

    summary_path = root / old_data_dir / "summary.csv"
    processing_dir = root / scope / strain / data_dir / "processing"
    fold_index_path = processing_dir / "fold_stage.csv"
    hatch_index_path = processing_dir / "hatch_index.csv"

    result = {"dataset": str(root / scope / strain / data_dir), "fold": None, "hatch": None}

    if not summary_path.exists():
        tqdm.write(f"  SKIP (no summary.csv): {summary_path}")
        return result

    summary = pd.read_csv(summary_path)

    # --- fold_index.csv ---
    if "fold" not in summary.columns:
        tqdm.write(f"  SKIP fold (no 'fold' column): {summary_path}")
    elif not fold_index_path.exists():
        tqdm.write(f"  SKIP fold (no fold_stage.csv): {fold_index_path}")
    else:
        fold_index = pd.read_csv(fold_index_path)
        n = min(len(summary), len(fold_index))
        fold_index.loc[:n - 1, "corr_t_fold_burst"] = (
            summary["fold"].iloc[:n].values // BURST_SIZE
        )
        fold_index.to_csv(fold_index_path, index=False)
        result["fold"] = "ok"

    # --- hatch_index.csv ---
    if "hatch" not in summary.columns:
        tqdm.write(f"  SKIP hatch (no 'hatch' column): {summary_path}")
    elif not hatch_index_path.exists():
        tqdm.write(f"  SKIP hatch (no hatch_index.csv): {hatch_index_path}")
    else:
        hatch_index = pd.read_csv(hatch_index_path)
        n = min(len(summary), len(hatch_index))
        hatch_index.loc[:n - 1, "corr_hatch_index"] = summary["hatch"].iloc[:n].values
        hatch_index.to_csv(hatch_index_path, index=False)
        result["hatch"] = "ok"

    return result


def main():
    parser = argparse.ArgumentParser(description="Migrate old staging data to new index CSVs.")
    parser.add_argument("backlog_csv", help="Path to backlog_datasets.csv")
    args = parser.parse_args()

    backlog = pd.read_csv(args.backlog_csv)
    print(f"Processing {len(backlog)} datasets from {args.backlog_csv}")

    skipped_fold = skipped_hatch = updated_fold = updated_hatch = 0

    for _, row in tqdm(backlog.iterrows(), total=len(backlog), desc="Migrating"):
        res = migrate_row(row, ROOT)
        if res["fold"] == "ok":
            updated_fold += 1
        else:
            skipped_fold += 1
        if res["hatch"] == "ok":
            updated_hatch += 1
        else:
            skipped_hatch += 1

    print(f"\nDone.")
    print(f"  fold_stage.csv  — updated: {updated_fold}, skipped: {skipped_fold}")
    print(f"  hatch_index.csv — updated: {updated_hatch}, skipped: {skipped_hatch}")


if __name__ == "__main__":
    main()
