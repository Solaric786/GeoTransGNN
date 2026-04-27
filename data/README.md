# data

This folder is a placeholder for input data used by the GeoTransGNN workflow.

## Public release note
The raw Hatu geochemistry dataset is not redistributed in this repository unless public sharing is explicitly permitted by the data owners.

## Expected main input
The workflow is designed to start from the raw Hatu geochemistry CSV file, then clean it inside the notebook/code to obtain the final paper-aligned dataset.

Expected fields include:
- Au
- x and y coordinates, or one combined coordinate field that can be parsed into x and y

## User instruction
Place your input CSV file in this folder, then update the file path in the notebook or script before running.
