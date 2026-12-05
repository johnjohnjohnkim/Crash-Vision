# After annotating: what's left (follow in order)

**Due: Dec 7, 11:55 pm.** Deliverables: tested code, final report, reproducibility appendix, performance numbers.

---

## Step 1. Get ALL labels in one place
You need three files in `data/labels/`: `ethan.csv` (done), `john.csv`, `james.csv`.

Check what's missing:
```bash
python run_all.py
```
It prints `ethan: 210/210`, `james: x/210`, ... and stops until every number is full.
If it doesn't stop and instead starts working, labels are complete.

## Step 2. Put the code on GitHub (it's only on your laptop right now)
The files `train.py`, `extract_features.py`, `evaluate.py`, `run_all.py` etc. are NOT on GitHub yet.
Ask Claude: *"push the crashvision folder to a new branch called pipeline"* (or do it by hand).
Everyone's label CSVs must be in `data/labels/` before you go to Step 3.

## Step 3. Run the model (one command)
Pick ONE place:

**A. Kaggle (GPU, no laptop needed)**
1. `python tools/make_bundle.py` creates `crashvision_bundle.zip`
2. kaggle.com, Datasets, New Dataset, upload the zip (private)
3. New Notebook, File, Import `notebooks/kaggle_run.ipynb`
4. Add inputs: your bundle dataset + "car crash dataset ccd"
5. Settings: GPU T4, Internet On
6. **Save Version, Save & Run All**
7. When done, download the Output (`crashvision_results.zip`)

**B. Any laptop**
```bash
pip install -r requirements.txt
python run_all.py --final
```
Takes about 15 minutes on CPU.

> `--final` scores the locked test set. **Do it once.** If you rerun after seeing the test score and
> change things, the result no longer counts as honest. To only look at validation first, drop `--final`.

Crashed or disconnected? Just run the same command again. It skips finished steps.

## Step 4. Read the results (everything is in `results/report/`)
| File | What to do with it |
|---|---|
| `summary.md` | The main table (m0 = baseline, m1, m2_gru) + the "Success check" line. Paste into the report. |
| `slices.md` | Day vs night, weather. This is the proposal's **failure test**. Write 2-3 sentences: where is the model worse? |
| `confusion.png`, `coverage.png`, `reliability.png` | Put in the report as figures |
| `worst_mistakes.csv` | Watch those 10 clips. Fill the `what_it_missed` column. This is your **error analysis** |

**Expect this:** about 80% of clear clips are "other at fault", so the baseline already scores around 80%.
The proposal wants +15 points over baseline AND F1 >= 0.75, which would mean about 95% accuracy.
It will probably say **NOT MET**. That's fine. Report it honestly and explain why (small dataset, imbalanced classes).
Look at F1 and macro-F1 too, they tell the real story.

## Step 5. Audio (the proposal mentioned it)
The proposal's fallback plan allows dropping audio. Easiest: one sentence in the report,
"audio was dropped (fallback plan) because <clips have no usable audio / time>".
Check if clips even have sound: `ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 videos/Crash-1500/000001.mp4`
(prints nothing = no audio).

## Step 6. Write the report
Copy these headings. The source of each number is in brackets.
1. Problem and scope (proposal)
2. Data: 630 clips, how filtered, label counts [`data/labels_v1.csv`], who labelled what
3. Labelling method (`docs/LABELLING.md`). Say: no double-labelling, so no agreement score. List it as a limitation.
4. Models: m0 majority baseline, m1 pooled logistic regression, m2 GRU (`configs/`, `src/models.py`)
5. Results [`summary.md`] + success check
6. Failure test [`slices.md`]
7. Error analysis [`worst_mistakes.csv`] and confidence/calibration [`reliability.png`, `coverage.png`]
8. Limitations: small data, class imbalance, label subjectivity, one labeller per clip
9. Reproducibility appendix (Step 7)

## Step 7. Reproducibility appendix (just list these)
- `requirements.txt` (pinned versions)
- `configs/*.yaml` (every setting) and seeds `[0, 1, 2]`
- `splits/split_v1.csv` (locked split, committed)
- `data/labels_v1.csv` (merged labels)
- `results/experiment_log.csv` (every run: settings, metrics, date)
- `decisions.md` (design choices)
- The exact command: `python run_all.py --final`
- Git commit hash. Runs on Kaggle log `no-git`, so write down the GitHub commit hash yourself.

## Step 8. Submit
- Push final code, labels, splits, `results/experiment_log.csv`, and `results/report/` to GitHub
- Submit the report PDF by **Dec 7, 11:55 pm**

---

## Don'ts
- Don't edit `splits/split_v1.csv` or `labels_v1.csv` once made
- Don't rerun `--final` after tuning on what you saw
- Don't flip videos horizontally (swaps driving side)
- Never commit the videos (they're gitignored)
