#!/bin/bash

###################################################################
#Script Name    : process_backlog.sh
#Description    : Process each dataset in a backlog CSV by passing
#                 columns to emotility_pipeline.sh
#Args           : <csv_file>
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

# Skip header line; columns: acquisition_dir,position,scope,strain,date,data_dir
tail -n +2 "$csv_file" | while IFS=',' read -r acquisition_dir position scope strain date data_dir; do
    echo "Processing: instrument=$scope strain=$strain date=$data_dir"
    "$script_dir/emotility_pipeline.sh" -i "$scope" -s "$strain" -d "$data_dir" --overwrite
    if [ $? -ne 0 ]; then
        echo "Pipeline failed for instrument=$scope strain=$strain date=$data_dir. Continuing..."
    fi
done
