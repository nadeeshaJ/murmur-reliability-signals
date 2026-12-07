# Label-free warning signals for unreliable AI decisions in paediatric heart murmur screening

Code, frozen analysis plan and results for the study *"Model Uncertainty or Recording Quality? Label-Free Warning Signals for Unreliable AI Decisions in Paediatric Heart Murmur Screening"* (D. N. Jayasuriya, S. Azizi Sazi, M. Ghahremanzamaneh; Dublin Business School).

The study asks: at a fixed review budget, which label-free signal best identifies the screening system's wrong decisions, so they can be sent for re-recording or human review?

The monitored system is the CRNN three-seed ensemble from the companion study [murmur-referral](https://github.com/nadeeshaJ/Stronger-not-different-murmur-referral) (code: doi:10.5281/zenodo.24223559; predictions: doi:10.5281/zenodo.24223748). Three signals were compared:
- **M**, the margin from the decision threshold;
- **D**, disagreement between seeds;
- **Q**, a periodicity-based recording-quality index;

plus architecture disagreement and random selection as comparators. No model is trained here; the frozen models and predictions of the companion study are reused.

## Headline results (mixed stream, 50% of encounters corrupted, 20% set aside)

| Signal | All errors set aside | Missed murmurs set aside | False alarms set aside |
|---|---|---|---|
| Seed disagreement (D) | 52% | 9% | 57% |
| Architecture disagreement (A) | 40% | 17% | 43% |
| Margin (M) | 38% | 40% | 38% |
| Recording quality (Q) | 22% | 13% | 23% |
| Random | 20% | 20% | 20% |

Full tables are in `results/`, figures in `figures/`, and the numbers used in the paper in `results/paper_numbers/`.

## Pre-registration and integrity
- `protocol/analysis_plan.md` was frozen before any outcome label was used. Its SHA-256 and the analysis-code hash are recorded in `protocol/FREEZE.json`.
- `protocol/frozen_code/` holds the exact code as frozen.
- `protocol/deviations.md` lists every deviation:
  1. a numerical tolerance;
  2. conservative inference found in the null simulation;
  3. path changes made for this public release, which reproduce every result byte for byte.
- Check the hashes with `python scripts/verify_freeze.py`.
- Post hoc analyses (labelled as such in the paper) are in `posthoc/`:
  - `null_check.py`, which verifies the null simulation (deviation 4);
  - `logit_seed_sd.py`, which tests seed disagreement on the logit scale and the score's closeness to 0.5 (deviation 5).

  Seed disagreement measured on the logit scale performed at random level. Its pre-specified probability-scale advantage reflects where the score lies, not disagreement.

## Setup
1. Python ≥ 3.10, then `pip install -r requirements.txt`.
2. Put the companion repository [murmur-referral v1.0.0](https://github.com/nadeeshaJ/Stronger-not-different-murmur-referral) next to this folder, or set `MURMUR_REFERRAL_DIR` to its location.
   - Unpack its prediction deposit (doi:10.5281/zenodo.24223748) into it, which provides `runs/` and `runs_corrupt/`.
   - Only the recording-quality step needs the raw audio. For CirCor, download CirCor DigiScope v1.0.3 from PhysioNet into `murmur-referral/data/raw/`. For ZCHSound, follow the companion repository's instructions.

## Reproduce
```
python scripts/q_compute.py zch                       # recording quality, ZCHSound (needs raw audio)
python scripts/q_compute.py circor 0 2770             # recording quality, CirCor x 15 conditions (needs raw audio)
python scripts/pack_predictions.py                    # packs companion predictions into data/clean_preds.npz
python scripts/null_sim.py 1000                       # null simulation of the fixed-abstention design
python scripts/run_analysis.py --labels real          # all results in results/
python scripts/make_figures.py                        # figures/
python scripts/make_numbers.py                        # results/paper_numbers/ (in-text numbers, Table I)
```
The packed inputs are already in `data/`, so the last four steps run without raw audio:
- `clean_preds.npz`: final-epoch probabilities of the 1,125 companion models;
- `zchsound_scores.npz`: companion-model scores on ZCHSound;
- `q_circor.csv` and `q_zch.csv`: recording-quality scores.

`run_analysis.py --labels sim` runs the same pipeline on simulated labels (the dry run used before the freeze).

## Data
- CirCor DigiScope v1.0.3 (PhysioNet, doi:10.13026/tshs-mw03) and ZCHSound are not redistributed.
- Files in `data/` are derived values: model probabilities and per-recording quality scores, keyed by the datasets' public identifiers.
- Murmur labels are read from the companion repository's cohort files.

## Licence
MIT (code). See `LICENSE`.
