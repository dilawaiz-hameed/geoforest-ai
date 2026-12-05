# Label-transfer dataset: tree counts per Sentinel-2 cell

Covers FR19 to FR21 and success criterion SC5 (at least 10,000 cells).

    python build_dataset.py        # resumable: blocks already in cells/ are skipped

## Output
- `cells_all.csv`: one row per 10 m cell. `summary.json`: totals. `previews/`: each block with its detections drawn.
- Columns: cell id and position (UTM 43N, EPSG:32643), `tree_count`, `mean_score`, source Maxar tile and date,
  detector, Sentinel-2 scene and date, blue/green/red/nir values, `s2_clear`.

## How the counts were made
Pretrained DeepForest on 40 m windows of 0.305 m Maxar Open Data imagery, the same setup that was scored
against the team's hand labels. A tree belongs to the cell holding its box centre. Cells not fully covered by
imagery are left out.

## Limits, to state in the report
- These are **detector counts, not ground truth**. On the eight hand-labelled patches this detector scored
  F1 0.45 (Abeer) and 0.44 (Nashwa) and counted 314 trees where Abeer marked 255.
- Hand labels exist only for the hill tiles; there is **no accuracy figure for the Swat blocks**.
- Only fully covered 500 m blocks are used, spread evenly from greenest to barest, so they are not a random sample.
- Sentinel-2 values are raw L2A digital numbers; check the processing-baseline offset before comparing dates.
- No Dir imagery is included.
- Imagery: Maxar Open Data (CC BY-NC 4.0, non-commercial) and Copernicus Sentinel-2 L2A via Earth Search.
