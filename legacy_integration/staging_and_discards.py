"""
Migrate staging data from old summary.csv format to new fold_stage.csv, hatch_index.csv,
and summary.csv.

For each dataset in the backlog CSV:
  - Reads fold/hatch/discard/flag from root/acquisition_dir/summary.csv
  - Updates corr_t_fold_burst in root/scope/strain/data_dir/processing/fold_stage.csv
    (fold // 21 converts frame index to burst index)
  - Updates corr_hatch_index in root/scope/strain/data_dir/processing/hatch_index.csv
  - Updates process_discard and analysis_flag in root/scope/strain/data_dir/summary.csv
    (old row index maps to embryo index in new summary)
"""

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from embryo_motility.logging import setup_logger

ROOT = Path("/home/brittinc/bigd1/emotility/data")
BURST_SIZE = 21


def migrate_row(row: pd.Series, root: Path) -> dict:
    old_data_dir = row["old_data_dir"]
    scope = row["scope"]
    strain = row["strain"]
    data_dir = row["data_dir"]

    summary_path = root / old_data_dir / "summary.csv"
    dataset_dir = root / scope / strain / data_dir
    processing_dir = dataset_dir / "processing"
    fold_index_path = processing_dir / "fold_stage.csv"
    hatch_index_path = processing_dir / "hatch_index.csv"

    result = {"dataset": str(dataset_dir), "fold": None, "hatch": None, "flags": None}

    log_dir = dataset_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(dataset_dir, "migrate_old_staging")

    if not summary_path.exists():
        msg = f"SKIP (no summary.csv): {summary_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
        return result

    summary = pd.read_csv(summary_path)

    # --- fold_index.csv ---
    if "fold" not in summary.columns:
        msg = f"SKIP fold (no 'fold' column): {summary_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
    elif not fold_index_path.exists():
        msg = f"SKIP fold (no fold_stage.csv): {fold_index_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
    else:
        fold_index = pd.read_csv(fold_index_path)
        n = min(len(summary), len(fold_index))
        fold_index.loc[:n - 1, "corr_t_fold_burst"] = (
            summary["fold"].iloc[:n].values // BURST_SIZE
        )
        fold_index.to_csv(fold_index_path, index=False)
        result["fold"] = "ok"
        logger.info(f"Updated fold_stage.csv ({n} rows) from {summary_path}")

    # --- hatch_index.csv ---
    if "hatch" not in summary.columns:
        msg = f"SKIP hatch (no 'hatch' column): {summary_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
    elif not hatch_index_path.exists():
        msg = f"SKIP hatch (no hatch_index.csv): {hatch_index_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
    else:
        hatch_index = pd.read_csv(hatch_index_path)
        n = min(len(summary), len(hatch_index))
        hatch_index.loc[:n - 1, "corr_hatch_index"] = summary["hatch"].iloc[:n].values
        hatch_index.loc[:n - 1, "corr_hatch_burst_index"] = (
            summary["hatch"].iloc[:n].values // BURST_SIZE
        )
        hatch_index.to_csv(hatch_index_path, index=False)
        result["hatch"] = "ok"
        logger.info(f"Updated hatch_index.csv ({n} rows) from {summary_path}")

    # --- summary.csv (discard / flag) ---
    has_discard = "discard" in summary.columns
    has_flag = "flag" in summary.columns
    summary_new_path = dataset_dir / "summary.csv"

    if not has_discard and not has_flag:
        msg = f"SKIP flags (no 'discard' or 'flag' columns): {summary_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
    elif not summary_new_path.exists():
        msg = f"SKIP flags (no summary.csv): {summary_new_path}"
        tqdm.write(f"  {msg}")
        logger.warning(msg)
    else:
        new_summary = pd.read_csv(summary_new_path)
        old_discard = summary["discard"].reset_index(drop=True) if has_discard else None
        old_flag = summary["flag"].reset_index(drop=True) if has_flag else None

        def _lookup(series, idx):
            return int(series.iloc[idx]) if series is not None and idx < len(series) else 0

        new_summary["process_discard"] = new_summary["embryo"].apply(
            lambda idx: _lookup(old_discard, idx)
        )
        new_summary["analysis_flag"] = new_summary["embryo"].apply(
            lambda idx: _lookup(old_flag, idx)
        )
        new_summary.to_csv(summary_new_path, index=False)
        result["flags"] = "ok"
        logger.info(f"Updated summary.csv flags ({len(new_summary)} rows) from {summary_path}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Migrate old staging data to new index CSVs.")
    parser.add_argument("backlog_csv", help="Path to backlog_datasets.csv")
    args = parser.parse_args()

    backlog = pd.read_csv(args.backlog_csv)
    print(f"Processing {len(backlog)} datasets from {args.backlog_csv}")

    skipped_fold = skipped_hatch = skipped_flags = 0
    updated_fold = updated_hatch = updated_flags = 0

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
        if res["flags"] == "ok":
            updated_flags += 1
        else:
            skipped_flags += 1

    print(f"\nDone.")
    print(f"  fold_stage.csv  — updated: {updated_fold}, skipped: {skipped_fold}")
    print(f"  hatch_index.csv — updated: {updated_hatch}, skipped: {skipped_hatch}")
    print(f"  summary.csv     — updated: {updated_flags}, skipped: {skipped_flags}")


if __name__ == "__main__":
    main()
