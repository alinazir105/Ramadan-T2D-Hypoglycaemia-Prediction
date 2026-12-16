# Hypoglycaemia prediction in type 2 diabetes during Ramadan fasting

MS Data Science research project, FAST-NUCES Karachi. Work in progress (December 2026).

## In one paragraph

People with type 2 diabetes (T2D) who fast during Ramadan are at higher risk of hypoglycaemia, but no deep learning work exists for this group, and no Ramadan T2D glucose time series is public. This repository holds the **first stage**: building and evaluating a one-hour-ahead hypoglycaemia warning model on a large public non-Ramadan T2D dataset (Shanghai T2DM), and measuring how different that population is from the published Ramadan cohort (PROFAST-IT). The next stage, testing whether the model transfers to Ramadan data, depends on data from the PROFAST research group, which has been requested.

## Main findings so far

1. **The public CGM data is usable, with caveats.** 109 files from 100 patients, glucose every 15 minutes, meals logged. The sensor reads lower than finger-pricks (on average 15.6 mg/dL lower, and more than 20 lower in 34 of 94 files), so some "events" are probably sensor error.
2. **A warning model beats a simple rule, but only modestly, and a neural network does not beat simple models.** With 5% of hours allowed to raise an alarm, logistic regression, gradient boosting and a 36-hour LSTM all reach a PR-AUC of about 0.19 to 0.20, which is about 18 times the level of random guessing (0.011). A rule that only looks at the current glucose reaches 0.149.
3. **Two unreliable files inflate every score.** Two files (2077 and 2075, where the sensor often sits at its floor) are 1.0% of the hours but 13% of the positive hours. Every model scores lower without them, so the results **without** them are the headline.
4. **The Ramadan cohort looks different from the training population.** The 13 PROFAST-IT patients are better controlled (median HbA1c 7.3% against 8.5%), much heavier (median BMI 33.2 against 23.8), younger (median age 50 against 62) and more often male (77% against 54%). A model trained on Shanghai data therefore cannot be assumed to transfer.

## Headline result

Trained **and** tested without the two flagged files. 5% of hours (1,352) may raise an alarm. 290 positive hours out of 27,043.

| Method | PR-AUC | recall@5% |
|---|---|---|
| Random guessing | 0.011 | 0.050 |
| Rule A: current glucose level (no training) | 0.149 | 0.541 |
| Logistic regression | 0.190 | 0.679 |
| Gradient boosting | 0.192 | 0.641 |
| LSTM, 36 hours (mean of 3 seeds) | 0.197 | 0.649 |

*PR-AUC is the main metric because only 1.2% of hours are positive. recall@5% is the share of all events caught by the 5% alarms. The three learned models are within the noise of each other (seed-to-seed spread 0.02, fold-to-fold spread 0.1). An ensemble of three LSTM seeds scores 0.216, but it is not comparable with single baselines.*

## What was done

| Notebook | Question | Answer in one line |
|---|---|---|
| `01_hba1c_clustering_profast_vs_shanghai` | Do the 13 PROFAST-IT patients resemble the Shanghai patients? | No. They differ most in BMI (about 3 standard deviations higher), and sit further from the Shanghai cluster centres (median distance 1.97 against 1.02). |
| `02_shanghai_cgm_exploration` | Can the CGM files define hypoglycaemia events, and can we trust them? | Yes, with care: 367 events in 61 of 100 patients, but the sensor reads low in many files. 15 files cannot be checked against finger-pricks. |
| `03_hourly_dataset` | How do we turn the files into something a model can learn from? | One row per hour per file. Label = a new event starts in the **next** hour. Hours where the patient is already low are removed. 27,308 rows, 334 positives (1.22%). |
| `04_baselines_patient_cv` | How well do simple methods do, and how much do the flagged files matter? | Models reach PR-AUC about 0.19 without the flagged files. They score 0.01 to 0.05 higher with them. |
| `05_lstm_36h_windows` | Does a sequence model on 36 hours of history do better? | No. It ties the simple models. Early stopping made results depend on the random seed, so a fixed 60 epochs is used. |

**Evaluation design.** All hours of a patient are in one fold (5-fold, by patient), so no model is tested on a patient it trained on. Scaling and other fitting use only training data. Features use only information up to the end of the hour; the label looks only at the next hour. All learned models use the same folds and the same `evaluate` function.

## If you only have 10 minutes

1. This file.
2. The "answer in brief" at the top of `05_lstm_36h_windows` (the headline table and four take-aways).
3. Step 10 of `04_baselines_patient_cv` (why the flagged files matter, with the checks behind it).

## Limitations

- **Noisy labels.** Events come from a sensor that reads lower than finger-pricks in many files. Finger-pricks were taken at scheduled times, so they cannot confirm or rule out night-time lows.
- **Few events.** 290 positive hours without the flagged files, about 47 to 64 per fold. Differences below about 0.02 to 0.03 in PR-AUC are noise.
- **No Ramadan data yet.** Nothing here is a Ramadan result. Gaps between logged meals (546 of 3,693 last 14 hours or more) are only a rough proxy for a fast.
- **One set of folds, three seeds, no tuning** of any model. The LSTM received more design attention than the baselines, so its score is slightly optimistic and the tie is a conservative result for the simple models.
- **The explanation for the flagged files is a hypothesis.** The checks fit sensor artefacts but do not prove it.
- **Hypoglycaemia definition.** The threshold (70 mg/dL, two or more consecutive readings) follows ADA level 1 guidance. The cut-offs used by the PROFAST studies are not stated in the text available to us.

## Next steps

1. Obtain the time-stamped Ramadan CGM data from the PROFAST group (requested, pending). Test whether the Shanghai-trained model transfers, and fine-tune if it helps.
2. Find out which features can transfer. Meal logs may not exist in the Ramadan data, so measure how much is lost with glucose-only and time-of-day features.
3. Level 2 hypoglycaemia (below 54 mg/dL), a test on the Shanghai patients who most resemble the PROFAST cohort, and reweighting for the population difference.
4. Window length (6, 12, 24, 36 hours), a fair ensemble check, and light tuning of all models.

## Repository layout

```
notebooks/   analysis notebooks, run in order 01 to 05
src/         cgm_utils.py: shared functions (load a file, find event starts)
data/        local data and saved scores, NOT committed (see data/README.md)
docs/        research proposal (PDF) and notes
```

## Reproducing the results

```
pip install -r requirements.txt
```

1. Download the Shanghai T2DM dataset from its original source (check its licence) and place it as described in `data/README.md`.
2. Run notebooks in order: 02, then 03 (writes `data/hourly_dataset.csv`), then 04 (writes `data/folds.csv` and the saved baseline scores), then 05.
3. Notebook 05 trains the LSTM many times and takes about 90 minutes in total on a CPU.

No patient data is stored in this repository.

## References

- PROFAST-IT Ramadan study (Elhadd et al., 2020): https://pubmed.ncbi.nlm.nih.gov/32858096/
- PROFAST-3 (2025): https://pmc.ncbi.nlm.nih.gov/articles/PMC12439493/
- Temporal and Behaviour-Aware Multimodal Modelling for Hour-Ahead Hypoglycaemia Prediction During Ramadan Fasting in Type 1 Diabetes (Sensors, 2026): https://pmc.ncbi.nlm.nih.gov/articles/PMC13119999/
- ADA Standards of Care in Diabetes, 2024, Table 6.4 (classification of hypoglycaemia): https://doi.org/10.2337/dc24-S006
- Shanghai T2DM dataset: cite from the dataset's own page (confirm the exact reference before publication).
