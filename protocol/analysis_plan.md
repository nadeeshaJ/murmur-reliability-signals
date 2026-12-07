# Analysis plan: label-free reliability signals for paediatric murmur screening

**Status:** FROZEN 7 Dec 2026, before any outer-test label was joined. The SHA-256 of this file is recorded in `protocol/FREEZE.json`; the analysis-code hash is added there before labels are joined. Later changes are logged as deviations.
**Author:** D. Nadeesha Jayasuriya. **Supervisor:** Shahram Azizi Sazi (Dublin Business School).
**Target:** IEEE EMBC 2027 (4 pages).

## 1. Question
When a murmur-screening model is used on real recordings, can a label-free signal tell in advance which decisions are likely to be wrong? Does setting those encounters aside (re-record or human review) remove more errors than setting aside the same number at random, or by the model's own score?

This is a new analysis of an existing, frozen model set. No model is trained or retrained, and no model or calibrator is changed.
- **One operating point is new:** the decision threshold of the three-seed ensemble (Section 3). The earlier study evaluated that ensemble only at a workload-matched top-*M* operating point. This threshold is set from development (inner out-of-fold) predictions only, using the earlier study's 90%-sensitivity rule, with no tuning against outer-test outcomes.
- The study does not re-estimate any result of the earlier second-opinion study.
- **Framing:** the signals are established ideas. Model margin, ensemble disagreement, periodicity-based heart-sound quality (Kumar et al., Physiol. Meas. 2011; Tang et al., 2021) and selective abstention are not claimed as new. The contribution is a controlled, workload-matched comparison in paediatric murmur screening: does a cheap acoustic quality measure tell us anything about model failure that the model's own confidence and seed disagreement do not? The result is reported whichever signal wins.

## 2. Inputs (all read-only)
- **Cohort and folds:**
  - CirCor DigiScope v1.0.3, 802 encounters / 744 individuals / 2,770 recordings;
  - `murmur-referral/data/derived/folds.csv` (sha256 091d7697…);
  - 5 partitions × 5 outer × 5 inner folds, grouped by individual.
- **Models:** the 1,125 frozen models of `murmur-referral` (code release v1.0.0, doi:10.5281/zenodo.24223559). Final-epoch encounter probabilities from `runs/*/preds.npz` (inner out-of-fold and outer test).
- **Corrupted audio:**
  - the 14 conditions in `murmur-referral/runs_corrupt/*.npz`;
  - corruption is regenerated where needed with the frozen `murmur.corrupt.apply` and its per-(recording, condition) seeds.
- **External:** ZCHSound scores in `murmur-referral/results/external/zchsound_scores.npz` (941 clean + 318 noisy recordings, one per child).
- **Disclosure:** outer-test labels of CirCor and ZCHSound were used in the earlier study. This analysis is therefore not blind to the data, only to its own outcomes, and the paper will say so.

## 3. The screening system being monitored
The CRNN three-seed ensemble, as recommended by the earlier study ("start from the strongest model and average its seeds").
- For each (partition, outer fold, inner model):
  - each seed's probability is Platt-calibrated, using the calibrator fitted on pooled inner out-of-fold scores exactly as in the frozen code;
  - the system score *s* is the mean of the three calibrated probabilities.
- The threshold *t* is the largest value giving ≥ 90% sensitivity on the pooled inner out-of-fold *s* of that (partition, outer fold).
- The decision is positive if *s* ≥ *t*.
- **Error:** the decision differs from the CirCor murmur label (false negative or false positive).
- One replicate = (partition, inner model), so 25 per encounter.
- **Pre-freeze check (development labels only):** the pooled out-of-fold sensitivity is ≥ 0.90 in every (partition, outer fold).

## 4. Reliability signals
All signals are computed without labels and are fixed here, with no tuning on outcomes.

| ID | Signal | "Less reliable" means | Deployable with |
|---|---|---|---|
| M | Margin: |logit *s* − logit *t*| | small | the system itself |
| D | Seed disagreement: SD of the three calibrated seed probabilities | large | the system itself |
| Q | Recording quality: envelope periodicity, taken as the **minimum** over the encounter's recordings | low | audio only |
| A | Architecture disagreement: SD of the three architectures' three-seed means (comparator) | large | two extra architectures |
| R | Random abstention (comparator) | — | — |

- **R is not a single random ordering.** It is the exact expectation under random selection: each encounter is set aside with probability *q*, so its expected contribution is *q* × its error indicator.

- **Definition of Q:**
  - band-pass 20–1000 Hz (frozen preprocessing);
  - homomorphic envelope (log-Hilbert magnitude, 8 Hz low-pass, then exponentiated), downsampled to 50 Hz and mean-centred;
  - the maximum of the normalised autocorrelation at lags 0.3–1.5 s (heart rates 40–200 bpm).
  - **Rationale:** heart sounds repeat each cycle, while noise and signal loss break that periodicity. Q is computed on the same (clean or corrupted) audio the model sees.
- The encounter takes the minimum over its recordings because the system's encounter score is the maximum over recordings, so a single bad recording can drive a false alarm.
- **Pre-specified combination (secondary):** DQ = the mean of the within-stream ranks of D and Q.
- **Aggregation sensitivity analysis (secondary):** Q taken as the **mean** over the encounter's recordings instead of the minimum.
  - Reason: the minimum can flag an encounter whose other recordings were good, and it tends to fall as the number of recordings rises.
  - The quality of the recording that produced the maximum model score would be a better alternative, but the archived predictions are encounter-level only. It is therefore not computed; this is reported as a limitation.

## 5. Test streams
- **S0, clean:** all outer-test encounters, original audio.
- **S1, mixed (primary):** each outer-test encounter is assigned to clean audio with probability 0.5, otherwise to one of the 14 corruption conditions with equal probability. All recordings of an encounter share its condition. Assignments use a fixed seed, with 20 draws.
- **S1 is a controlled simulation.** The 50/50 mix is a design choice, not an estimate of real-world prevalence. Sensitivity analyses repeat S1 with 25% and 75% of encounters corrupted. Results within S1 are also reported separately for its clean and corrupted encounters, to show whether a signal only finds the corrupted ones.
- **S2, per condition:** each corruption condition alone (secondary).
- **S3, external:** ZCHSound clean + noisy, frozen thresholds; descriptive only.

## 6. Outcomes
- **Abstention rule:** within each scored test fold (≈161 encounters) and each replicate and draw, set aside the top *q* of encounters ranked as least reliable by a signal. This is label-free, and the workload is matched across signals because every signal sets aside the same number of encounters.
- **Primary outcome:** errors caught at *q* = 20% in S1, i.e. the system's wrong decisions among the set-aside encounters, per 100 encounters.
- **Primary contrasts (Holm across 3):** Q vs M, Q vs D, D vs M.
- **Key secondary outcomes, reported in the main paper next to the primary:** missed murmurs caught (false negatives) and false alarms caught (false positives), separately, for M, D and Q at *q* = 20%.
  - The errors have different clinical costs: a missed murmur means a child is not referred, while a false alarm means an unnecessary referral.
  - They are not confirmatory, because missed-murmur counts are small.
- **Detecting is not correcting:** an error that is set aside has been *identified*, not corrected. Observed error capture and the simulated re-record scenario are reported separately.
- **Secondary outcomes:**
  - *q* = 10% and 30%;
  - error-detection AUROC per signal, with risk–coverage curves (error rate among retained encounters against the share retained, 0–100%) and the area under them;
  - per-condition results (S2) and the clean stream (S0);
  - comparators A and R and the combination DQ;
  - **re-record scenario:** each set-aside encounter is re-scored on its clean audio (optimistic upper bound), and errors after one re-record are compared with no gate.
- **External (S3, descriptive cross-dataset check, not validation):** Q's AUROC for separating the noisy from the clean ZCHSound subset; flag rate among retained recordings.
  - The noisy subset is all newborns and the clean subset is mostly older children, so the separation may reflect age, equipment or acquisition conditions as well as noise.
  - Errors against the CHD label are reported descriptively only, because a CHD label is not a murmur label.

## 7. Statistics
- Detection quantities are averaged over replicates and draws for each encounter, then summed within individual.
- **Test:** exact sign-flip test over individuals, as in the earlier study's frozen `stats.py`.
- **Intervals:** 95% individual-clustered percentile bootstrap (10,000 draws, seed 20261207).
- **Multiplicity:** Holm across the three primary contrasts; two-sided α = 0.05. Everything else is unadjusted and descriptive.
- A non-significant contrast is reported as "no detectable difference", never as equivalence.
- Age groups are reported descriptively only.

## 8. Pre-freeze checks (no outer-test labels)
1. Recomputed calibrators and thresholds give ≥ 90% pooled out-of-fold sensitivity in every (partition, outer fold).
2. Corrupted audio regenerated with the frozen corruption code reproduces the effective SNR values in `runs_corrupt/*_recordings.csv` (within 1e-6 dB).
3. Q is computed for every recording × condition (2,770 × 15) and every ZCHSound recording. Report the runtime and any failures.
4. `run_analysis.py` runs end to end on simulated labels.
5. **Null simulation for the new design** (abstention within fold, replicate and draw; 1,000 datasets):
   - uses the real encounters, individuals, folds, replicates and corruption draws, with simulated labels and errors;
   - two signals are exchangeable, so the null is true by construction, and their errors persist across replicates;
   - reports the type I error of the sign-flip test and the non-coverage of the bootstrap. Neither test nor intervals are changed after this check.

## 9. Limitations to report
- Same cohort and models as the earlier study.
- Encounter-level Q only (no recording-level model scores).
- Synthetic corruption.
- The re-record scenario is optimistic.
- ZCHSound has CHD rather than murmur labels.
- Review is simulated.
