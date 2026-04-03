#!/bin/bash

###################################################################
#Script Name    : process_backlog.sh
#Description    : Batch-processes a list of datasets through the
#                 embryo motility pipeline in three phases:
#                 1. Pre-migration pass: runs emotility_pipeline.sh
#                    --overwrite on each dataset to process raw data.
#                 2. Migration: runs migrate_old_staging.py on the
#                    whole CSV to migrate old staging data.
#                 3. Post-migration pass: runs --post-migration then
#                    --validation-only on each dataset to finish
#                    processing and verify results.
#Args           : <csv_file> — CSV with columns:
#                 acquisition_dir,position,scope,strain,date,data_dir
#Author         : Christopher Brittin
###################################################################

if [ $# -lt 1 ]; then
    echo "Usage: $0 <csv_file>"
    exit 1
fi

csv_file=$1

if [ ! -f "$csv_file" ]; then
    echo "Error: file not found: $csv_file"
    exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Claude Level >= 0

# Skip header line; columns: acquisition_dir,position,scope,strain,date,data_dir
tail -n +2 "$csv_file" | while IFS=',' read -r acquisition_dir position scope strain date data_dir _rest; do
    echo "Processing: instrument=$scope strain=$strain date=$data_dir"
    "$script_dir/emotility_pipeline.sh" -i "$scope" -s "$strain" -d "$data_dir" --overwrite
    if [ $? -ne 0 ]; then
        echo "Pipeline failed for instrument=$scope strain=$strain date=$data_dir. Continuing..."
    fi
done

# Claude Level >= 1
python "$script_dir/../legacy_integration/staging_and_discards.py" "$csv_file"


# Claude Level >= 2
# Skip header line; columns: acquisition_dir,position,scope,strain,date,data_dir
tail -n +2 "$csv_file" | while IFS=',' read -r acquisition_dir position scope strain date data_dir _rest; do
    echo "Processing: instrument=$scope strain=$strain date=$data_dir"
    "$script_dir/emotility_pipeline.sh" -i "$scope" -s "$strain" -d "$data_dir" --overwrite --post-migration
    if [ $? -ne 0 ]; then
        echo "Pipeline failed (post-migration) for instrument=$scope strain=$strain date=$data_dir. Continuing..."
    fi
    "$script_dir/emotility_pipeline.sh" -i "$scope" -s "$strain" -d "$data_dir" --overwrite --validation-only
    if [ $? -ne 0 ]; then
        echo "Pipeline failed (validation) for instrument=$scope strain=$strain date=$data_dir. Continuing..."
    fi
done

# Claude Level >= 3
python "$script_dir/../legacy_integration/test/batch_summary_replication.py" "$csv_file"


