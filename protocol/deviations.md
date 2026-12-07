# Deviations from the frozen analysis plan

1. **Pre-freeze check 2 tolerance (7 Dec 2026, logged before results were interpreted).** The plan required regenerated corrupted audio to reproduce the stored effective SNR within 1e-6 dB. 13 of 14 conditions agreed within 1.1e-8 dB. Clipping at the 99.9th percentile agreed within 2.2e-5 dB, which is floating-point precision at very high SNR values (the audio is identical). Reported in the paper as "within 3e-5 dB". No effect on any result.
2. **Pre-freeze check 5 outcome.** The null simulation showed conservative inference (type I error 0.000, bootstrap non-coverage 0.000 in both scenarios). As pre-specified, the tests and intervals were not changed. This is reported in the paper.
4. **Post hoc verification of the null simulation (7 Dec 2026, after the results).** Not part of the frozen analysis; it changes no result. `posthoc/null_check.py`:
   - (a) an independently coded Monte Carlo sign-flip test reproduced the frozen exact test's p-values (maximum difference 0.008, Monte Carlo error);
   - (b) on 1,000 null datasets with independent (non-budgeted) selection, the frozen test rejected in 4.9% and the bootstrap failed to cover zero in 5.2%.

   The conservativeness seen in check 5 therefore comes from the fixed set-aside budget, not the implementation. Also: Table I column headers shortened (layout only).
5. **Post hoc analyses of what seed disagreement measures (7 Dec 2026, after the results, prompted by an external review).** Not in the frozen plan; no pre-specified result changes. `posthoc/logit_seed_sd.py`:
   - seed disagreement computed on the logit scale set aside 20% of errors and 20% of missed murmurs in the primary stream, which is random level;
   - the ensemble score's closeness to 0.5, p(1-p), with no disagreement information, set aside 57% of errors, 63% of false alarms and 3% of missed murmurs.

   Interpretation: the pre-specified probability-scale seed disagreement works mainly through score location. These analyses are reported in the paper as post hoc.
