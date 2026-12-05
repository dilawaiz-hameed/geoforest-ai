# Deliverable 1: count trees, and show the count can be trusted

Output per area: tree count, trees per hectare, crown width per tree, and a human verdict.
Height ("depth") is **not** measurable from one top-down image. If needed later, compare with a
published canopy height map such as CHMv2 and label it as modelled.

## Loop
1. Cut 40 m patches from sharp imagery.
2. Two people count each patch **blank** (no proposals), separately. This is the reference.
3. Only then open machine proposals, accept or reject them, and approve or disapprove the patch.
4. Score each method against the reference: count error, precision, recall.

Blank first matters: people who see proposals tend to agree with them.

## First results (4 Dec 2026)
Annotated benchmark scene shipped with DeepForest (US open pine, not Pakistan), 61 reference crowns.
A match means the predicted centre falls inside the reference crown radius (lenient).

| Method | Image spacing | Count | Precision | Recall | F1 |
|---|---|---|---|---|---|
| DeepForest, native | 0.1 m | 55 | 0.73 | 0.66 | 0.69 |
| Claude, by eye | 0.31 m | 33 | 0.97 | 0.52 | 0.68 |
| DeepForest, 3x enlarged | 0.31 m | 49 | 0.69 | 0.56 | 0.62 |
| DeepForest | 0.31 m | 67 | 0.58 | 0.64 | 0.61 |
| Dark-spot baseline, untuned | 0.31 m | 195 | 0.20 | 0.64 | 0.30 |

Swat patches, counts only (no reference yet, so **no accuracy**):

| Patch | Claude | DeepForest | DeepForest 3x | Dark spots |
|---|---|---|---|---|
| sparse | 22 | 26 | 19 | 129 |
| orchard | 44 | 13 | 9 | 115 |
| plantation | 42 | 54 | 52 | 129 |
| dense | 32 | 48 | 39 | 165 |

Claude's marks: one pass, approximate positions, not repeatable by script. Confidence was fair on
sparse and orchard, low on plantation, very low on dense. Treat the dense number as a guess.

## Next experiments, in order
1. Blank-count the four patches (two people). How much do you disagree?
2. Add Gemini (`gemini_count.py`) and score everything against step 1.
3. Grow to about 20 patches across sparse, orchard, plantation and dense.
4. Tune the dark-spot baseline and DeepForest score threshold on half the patches, test on the other half.
5. Only if all fall short: fine-tune DeepForest on your reviewed patches (Kaggle GPU).

## Proposed pass mark (agree before step 2)
On open and orchard patches: count within 20% of the human reference and F1 of 0.7 or more.
Dense patches that two people cannot agree on are reported as "not countable at this sharpness".

## Using Claude or Gemini in an FYP
Fine as a proposal generator that a human checks, if disclosed with model name and date. It is not
ground truth. Ask your supervisor whether it can be the main method.

## Files
`make_chips.py` cuts patches, `run.py` runs counters and builds `review.html`,
`marks_claude.py` holds Claude's marks. Imagery: Maxar Open Data (non-commercial) and DeepForest's sample.

## Update: mountain patches (current set)
`review.html` now shows eight 40 m patches, m1 (sparse) to m8 (dense), from 0.36-0.37 m Maxar tiles near
35.4 N, 73.1-73.2 E (not Swat or Dir). Built by `make_mountain_chips.py` and `run_mountain.py`.
Patches were hand-picked from unsmeared spots, so results do not represent the whole tiles.
No reference counts exist yet. The earlier Swat page is kept as `review_swat.html`.
Counting rule: mark the crown, not its shadow. Re-running `run.py` would overwrite `review.html` with Swat.

## NEON check (4 Dec 2026)
38 annotated US forest plots (40 fetched, 2 non-square skipped), 1,779 reference crowns, zero-shot DeepForest,
lenient matching. 0.37 m is simulated by downsampling aerial imagery. Script: `datasets/neon/score_neon.py`.

| Input | Counted | P | R | F1 | Median count error per image | Images within 20% |
|---|---|---|---|---|---|---|
| 0.1 m | 1949 | 0.66 | 0.73 | 0.69 | 27% | 42% |
| 0.37 m | 2284 | 0.44 | 0.57 | 0.50 | 41% | 34% |
| 0.37 m, 3x | 2043 | 0.46 | 0.53 | 0.49 | 54% | 24% |

DeepForest was trained on NEON imagery, so expect worse elsewhere. Totals look close only because
over- and under-counts cancel across sites.

## Fine-tuned DeepForest (5 Dec 2026)
Trained on Kaggle (`finetune/finetune.ipynb`, NEON tiles reduced to 0.37 m); weights `finetune/best.pt`.
Same 38 plots, 1,779 crowns; score re-checked locally (F1 0.684).

| Model | Counted | P | R | F1 | Median count error | Plots within 20% |
|---|---|---|---|---|---|---|
| original | 2284 | 0.45 | 0.57 | 0.50 | 41% | 34% |
| fine-tuned | 1736 | 0.69 | 0.68 | 0.68 | 21% | 47% |

Better F1 on 36 plots, worse on 2. Still just under the 0.7 / within-20% pass mark, on US data.
Mountain m1-m8 fine-tuned counts: 21, 23, 22, 52, 40, 40, 32, 47. No reference yet. By eye, some circles
sit on bare ground (for example m1, m2, m4), so these counts are not validated.

## Hand labels on the mountain patches (5 Dec 2026): first mountain accuracy
Labels supplied by the team: Abeer m1-m8 (255 trees), Nashwa m1-m4 (99 trees), in `hand_labels/`.
No sign they were copied from a model (no circle identical to any model's). Score with `score_counts.py`.

People on m1-m4: counts differ 11% (m1), 18% (m2), 48% (m3), 2% (m4); position F1 0.75, 0.86, 0.76, 0.76.

| Method | F1 vs Abeer (8 patches) | F1 vs Nashwa (4 patches) |
|---|---|---|
| Claude, by eye (new, made before the labels were shared) | 0.58 | 0.63 |
| Claude, by eye (earlier) | 0.51 | 0.60 |
| DeepForest, original | 0.45 | 0.44 |
| DeepForest, 3x enlarged | 0.43 | 0.46 |
| DeepForest, NEON fine-tuned | 0.41 | 0.44 |
| Dark-spot baseline | 0.23 | 0.17 |

- **The NEON fine-tune (0.68 on US plots) does not carry over**: no better than the original here.
- No method reaches the proposed F1 0.7. People agree with each other above it (0.75-0.86).
- Totals mislead: fine-tuned counts 277 against Abeer's 255, yet F1 is 0.41.
- Many circles were left at the default size (2.5 m), which makes matching strict. With a larger
  minimum size all scores rise, but fine-tuned stays no better than the original.
- Only m1-m4 have two people. m5-m8 need a second count. Abeer's m7 (14 large circles) looks like a
  different rule from the other patches.
- Small, hand-picked sample: treat as a first reading, not a final result.

## Second count of m5-m8 (5 Dec 2026, Nashwa, blind, in the app)
129 trees: m5 38, m6 31, m7 29, m8 31. No suggestions used, and no sign of copying. All circles were
left at the default 4.1 m, and the four patches took about 4 minutes.

| Patch | Abeer | Nashwa | Count differs | Position F1 |
|---|---|---|---|---|
| m1 | 17 | 19 | 11% | 0.75 |
| m2 | 10 | 12 | 18% | 0.86 |
| m3 | 31 | 19 | 48% | 0.76 |
| m4 | 48 | 49 | 2% | 0.76 |
| m5 | 41 | 38 | 8% | 0.53 |
| m6 | 50 | 31 | 47% | 0.69 |
| m7 | 14 | 29 | 70% | 0.56 |
| m8 | 44 | 31 | 35% | 0.53 |

- People agree on m1-m4 (mean F1 0.78) but not on m5-m8 (0.58; still under 0.7 with equal circle sizes).
  Under the proposed rule, m5-m8 are "not countable at this sharpness" unless a careful recount with an
  agreed rule changes that.
- Models, all 8 patches: F1 0.44-0.50 against Nashwa, 0.41-0.58 against Abeer. None reaches 0.7.
  The NEON fine-tuned model is no better than the original against either person.
- The `dilawaiz` assisted pass is not used as a reference: it stayed close to Claude's circles.

## Bigger detector attempt (RT-DETRv2 ResNet-101, 5 Dec 2026): not completed
A first run failed through a setup fault (new score layers started at 0.5, not 0.01). After the fix, one
pass scored F1 0.63 on the 38 NEON plots and 0.10 on the mountain patches against Abeer. The full run was
stopped after 4 of 12 passes to meet the deadline (validation F1 0.54, 0.46, 0.54, 0.46) and was not
scored on the test sets. Script: `finetune/train_bigger.py`. Do not report it as a finished comparison.
