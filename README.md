# Model-based personalization of deep brain stimulation amplitude from short calibration recordings

Code, result files and scripts for the article "Model-Based Personalization of Deep Brain Stimulation Amplitude From Short Calibration Recordings in Virtual Patients With Parkinson's Disease" by Asif Nawaz and Ali Al Bataineh.

The study is in silico. Virtual patients are instances of the published mean-field basal ganglia-thalamocortical model of van Albada and colleagues (J. Theor. Biol. 257, 642-663 and 664-688, 2009), anchored to resting subthalamic recordings from two public datasets and given hidden traits. Each virtual patient undergoes a simulated 200-s calibration (60 s of rest off medication, a probe run with three stimulation amplitudes and 60 s of rest on medication) that is observed only through a sensed local field potential. An individualized model is identified from the calibration, continuous, single-threshold and dual-threshold amplitude policies are tuned on it by Gaussian-process Bayesian optimization, and the tuned policies are deployed on the virtual patient over a compressed medication cycle. They are compared with population policies, with one lower amplitude common to all patients, with direct Bayesian optimization and amplitude titration on the virtual patient, with two amplitude rules computed from the calibration features (the second also with refined coefficients), and with a verified policy that keeps the better of the model-tuned and population policies after one trial of each.

## Installation

The code is pure Python and runs on the CPU.

```
python -m pip install -r requirements.txt
```

`requirements.txt` pins numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.9.0 and matplotlib 3.11.1.

## Reproduction

```
python reproduce.py            # fast path from the shipped result files
python reproduce.py --check    # fast path, then compare every file with SHA256SUMS
python reproduce.py --full     # full path from the raw recordings
```

The fast path starts from the shipped files in `results/` and regenerates the identification accuracy, the anchoring check, all statistics in `results/analysis/`, the figures in `figures/` with the values written on them (`figures/fig_*_labels.json`), and `results/analysis/reported_values.json`, which holds the reported statistics with the source of each in `reported_values_sources.json`. Independent steps run at the same time (`--workers`, default 4), and the output of each step is written to `results/logs/`. It took between 8 and 15 minutes on the second machine listed below, depending on what else was running.

The full path first runs `scripts/download_data.py`, which fetches the Madrid recordings from Zenodo (record 10078352, version 1.0.0, CC BY 4.0) and the leading part of 40 runs of the Duesseldorf dataset that holds their first rest blocks from OpenNeuro (ds004998, version 1.2.2, CC0) into `data/` (about 35 GiB). The recordings are not redistributed here. It then runs every simulation, identification, optimization and deployment in the order listed in `reproduce.py`, simulates the example runs of three figures, and ends with the fast path. From the logged durations of its steps, a full run took about 30 hours on the machine that produced the result files, with eight concurrent steps (`python reproduce.py --full --workers 8`); the longest single step, direct optimization of the dual-threshold policy in the resampled cohort, took about 11 hours. This time does not include the two controls that were computed on the second machine, the fixed amplitude and the refined rule; deploying the refined rule in the four cohorts took about one hour there with ten processes. `--workers` sets the number of concurrent steps (default 4) and `--deploy-workers` the worker processes of each deployment step. Every random number is drawn from a fixed seed (see Seeds).

`scripts/timing.py` measures the wall-clock time of one simulated medication cycle and writes `results/analysis/timing.json`. Its content depends on the machine, so `reproduce.py` does not regenerate it.

## Machines and Python versions

| Purpose | Machine | Python |
|---|---|---|
| Experiments (all files in `results/` except those listed in the next row) | Windows 11, Intel Core Ultra 7 155U, 14 logical processors | 3.12.10 |
| Fixed-amplitude control (`results/dev/fixed_amplitude_grid.csv`, `results/dev/policy_fixed_continuous.json`, `results/<cohort>/fixed_amplitude.csv`), refined calibration-feature rule (`results/dev/rule_rule2_refined.json`, `results/<cohort>/refined_rule.csv`), example runs of three figures (`results/model/reference_states.*`, `results/model/single_ramp*`, `results/test/traces.csv`), timing (`results/analysis/timing.json`), statistics and figures; verification of the fast path | Windows 11 Pro, 13th Gen Intel Core i9-13900H, 20 logical processors, 64 GiB RAM | 3.13.17 |

Both used the package versions in `requirements.txt`. The fast path was verified on the second machine from the release archive in a fresh virtual environment with `python reproduce.py --check`; every regenerated file was identical to the shipped one.

## Main results

Test cohort (34 virtual patients from 21 participants). The table is printed by `python examples/summary_table.py test`.

| Family | Configuration | median J | median B | median U | better | difference [95% CI] |
|---|---|---|---|---|---|---|
| none | No stimulation | 0.959 | 0.959 | 0.000 |  |  |
| continuous | Population | 0.415 | 0.177 | 0.477 |  |  |
| continuous | Fixed amplitude | 0.390 | 0.239 | 0.302 | 59% | 0.026 [-0.036, 0.043] |
| continuous | Model-tuned | 0.407 | 0.234 | 0.313 | 71% | 0.029 [0.008, 0.047] |
| continuous | Verified | 0.402 | 0.217 | 0.477 | 68% | 0.029 [0.008, 0.047] |
| continuous | Probe-ratio rule | 0.588 | 0.106 | 1.000 | 21% | -0.191 [-0.219, -0.065] |
| continuous | Calibration-feature rule | 0.416 | 0.171 | 0.379 | 56% | 0.024 [-0.013, 0.050] |
| continuous | Refined rule | 0.399 | 0.194 | 0.303 | 76% | 0.040 [0.019, 0.061] |
| continuous | Titration, 3 trials | 0.408 | 0.222 | 0.444 | 76% | 0.010 [0.007, 0.045] |
| continuous | Titration, 5 trials | 0.394 | 0.226 | 0.360 | 85% | 0.031 [0.022, 0.059] |
| continuous | Direct, 5 trials | 0.420 | 0.208 | 0.548 | 68% | 0.010 [-0.001, 0.055] |
| continuous | Direct, 10 trials | 0.392 | 0.215 | 0.291 | 97% | 0.040 [0.023, 0.061] |
| continuous | Direct, 20 trials | 0.390 | 0.216 | 0.293 | 97% | 0.041 [0.028, 0.061] |
| single | Population | 0.395 | 0.221 | 0.341 |  |  |
| single | Model-tuned | 0.447 | 0.356 | 0.236 | 62% | 0.009 [-0.014, 0.035] |
| single | Verified | 0.395 | 0.224 | 0.316 | 59% | 0.009 [0.000, 0.035] |
| single | Direct, 10 trials | 0.558 | 0.542 | 0.045 | 12% | -0.144 [-0.259, -0.060] |
| single | Direct, 20 trials | 0.419 | 0.276 | 0.244 | 68% | 0.005 [-0.001, 0.026] |
| single | Direct, 40 trials | 0.392 | 0.250 | 0.238 | 94% | 0.019 [0.009, 0.040] |
| dual | Population | 0.421 | 0.171 | 0.500 |  |  |
| dual | Model-tuned | 0.409 | 0.256 | 0.304 | 82% | 0.035 [0.020, 0.047] |
| dual | Verified | 0.405 | 0.222 | 0.458 | 74% | 0.035 [0.020, 0.047] |
| dual | Direct, 10 trials | 0.421 | 0.231 | 0.209 | 68% | 0.030 [0.001, 0.053] |
| dual | Direct, 20 trials | 0.392 | 0.234 | 0.288 | 88% | 0.045 [0.029, 0.067] |
| dual | Direct, 40 trials | 0.391 | 0.223 | 0.305 | 94% | 0.046 [0.029, 0.070] |
| dual | Direct, 60 trials | 0.391 | 0.224 | 0.290 | 91% | 0.045 [0.029, 0.070] |

Column definitions:

| Column | Definition |
|---|---|
| Family | policy family: `continuous` (constant amplitude), `single` (single threshold), `dual` (dual threshold), `none` (no stimulation) |
| Configuration | way of obtaining the policy: population policy tuned on the development cohort (lowest mean cost); fixed amplitude, one lower amplitude for every patient (lowest median cost in the development cohort); model-tuned policy (no patient trial); verified policy (two patient trials); probe-ratio and calibration-feature rules (no trial); refined rule, the calibration-feature rule with coefficients tuned further on the development cohort (no trial); amplitude titration and direct Bayesian optimization on the patient with the stated number of patient trials |
| median J | cohort median of the cost J = B + 0.5 U + 0.05 D, where each patient's cost is the mean over four evaluation cycles |
| median B | cohort median of the beta burden, the mean beta envelope of the synaptic STN potential relative to the outcome reference (1 corresponds to a typical untreated state off medication) |
| median U | cohort median of the stimulation energy, the mean squared amplitude divided by the squared largest amplitude (10 mV) |
| better | share of patients whose cost is lower than under the population policy of the same family (titration, the rules and the fixed amplitude set a constant amplitude and are compared with the continuous population policy) |
| difference [95% CI] | median over patients of the population-policy cost minus the cost of the configuration (positive values favor the configuration), with a percentile bootstrap interval that resamples participants with all of their virtual patients (10 000 resamples) |

D is the command variation, the mean absolute change of the amplitude per unit time divided by the largest rate of change (40 mV/s).

## Layout

| Path | Content |
|---|---|
| `twin/model.py` | mean-field model, Heun integration with delays, published parameter sets |
| `twin/linear.py` | fixed points, linear spectra and stability of the model |
| `twin/cohort.py` | severity axis between the published healthy, parkinsonian and 20-Hz states |
| `twin/spectra.py`, `twin/fifread.py`, `twin/dusseldorf.py` | spectral features, FIF reader, Duesseldorf rest-block extraction |
| `twin/anchor.py`, `twin/patients.py` | anchoring to recordings, virtual patients and hidden traits |
| `twin/closedloop.py` | stimulation, recording and sensing model, medication cycle, policies, cost, stacked simulation with common random numbers |
| `twin/bo.py` | batched Gaussian-process Bayesian optimization |
| `twin/study.py` | calibration protocol, identification of the individualized model, policy optimization |
| `twin/rules.py` | amplitude rules computed from the calibration features |
| `twin/stats.py` | paired and participant-level statistics |
| `twin/plotstyle.py`, `twin/diagram.py` | figure style, shapes and arrows of the diagrams |
| `scripts/` | one script per step; `reproduce.py` lists the order |
| `tests/` | unit tests of the model, the spectral features and the statistics, and consistency checks of the result files |
| `examples/` | two short usage examples |
| `data/ds004998_selection.json` | the 40 Duesseldorf runs used (one per participant and medication state) |
| `results/model` | model verification, step-size check, reference states, single-threshold ramp check |
| `results/patients` | model library, recorded features and spectra, anchoring |
| `results/<cohort>` | patients, calibration, identified models, policies, trials and deployed outcomes |
| `results/analysis` | statistics, reliability analyses, reported values |
| `figures/` | figures as PDF and PNG, with the values written on each figure as JSON |
| `SHA256SUMS` | SHA-256 checksum of every other file |

## Tests and examples

```
python -m unittest discover -s tests
python examples/summary_table.py test
python examples/reference_states.py
```

The tests take a few seconds. `examples/summary_table.py` prints the outcome table of a cohort from the shipped files, and `examples/reference_states.py` simulates the model in its three reference states (about one minute).

## Terminology

| Article | Code |
|---|---|
| development, test, resampled and mismatch cohorts | `dev`, `test`, `synth`, `stress` |
| test cohort with 30 s or 120 s of rest; replicate calibrations | `test_rest30`, `test_rest120`; `test_cal1`, `test_cal2` |
| individualized model | `twin` (`twin.csv`; first identification step only: `twin_initial.csv`) |
| model-tuned policy; optimizer replicates; model from the rest recordings alone | method `twin`; `twin_opt1`, `twin_opt2`; `twinrest` |
| verified policy (independent noise in the two trials); variant with shared noise | method `checked_ind`; `checked` |
| population policy; direct optimization after n trials | `population`; `direct` with `budget` n |
| fixed amplitude; its verified version | `fixed` (`results/<cohort>/fixed_amplitude.csv`); `fixed_checked` (comparisons in `results/analysis/fixed_amplitude.csv` only) |
| amplitude titration with k trials | `titration` with `budget` k |
| probe-ratio rule; calibration-feature rule | `rule1`; `rule2` |
| refined rule; its verified version | `rule2_refined` in `results/<cohort>/refined_rule.csv` and `results/analysis/no_stimulation*.csv`, `refined` in the other tables of `results/analysis`; `refined_checked` (comparisons in `results/analysis/refined_rule.csv` only) |
| energy weight lambda of a retuned policy | column `lam` |
| STN, relay nuclei, GPe, GPi/SNr, TRN | `z`, `s`, `p2`, `p1`, `r` (for example `vzp2`, `vsp1`) |
| severity s off and on medication; delay scale c | `s_off`, `s_on`; `c` (`ct_scale` in the model) |
| stimulation efficacy g; amplitude u | `g`; `u` |
| threshold offset, noise SD, background level | `dtz`, `noise`, `kappa` |
| factors of the two STN-GPe connection strengths in the mismatch cohort | `m_p2z`, `m_zp2` |
| continuous policy: amplitude | `a` |
| single-threshold policy: threshold, largest amplitude, ramp rate | `thr`, `a`, `ramp` |
| dual-threshold policy: lower threshold, threshold gap, amplitude ratio, upper amplitude limit, ramp rate | `lo`, `gap`, `floor`, `a_max`, `ramp` |
| cost J = B + lambda U + w D | `J`, `B`, `U`, `V` (command variation D) |
| calibration features: peak frequency, peak heights off and on medication, envelope normalizer, probe ratios | `f_peak`, `peak_db_off`, `peak_db_on`, `b_cal`, `r0` to `r2` |

## Result files

`results/<cohort>/evaluation.csv` has one row per virtual patient, configuration and evaluation cycle: `pid` (virtual patient), `family` (`continuous`, `single`, `dual`, or `none` for no stimulation), `method`, `budget` (trials of direct optimization or titration, 0 otherwise), `lam` (energy weight of the cost), `seed` (evaluation cycle), `B` (beta burden relative to the outcome reference), `U` (normalized mean squared amplitude), `V` (command variation D) and `J` (cost at `lam`). The reported outcome of a patient is the mean over the four cycles. `patients.csv` lists each virtual patient with its source hemisphere (`source`, participant and hemisphere) and its anchored and hidden parameters; `twin.csv` the identified model and `twin_initial.csv` the model after the first identification step; `calibration.csv` the calibration features and `calib.npz` the sensing calibration with the initial state of the simulations; `check_trials.csv` the verification trials; `titration_trials.csv` the titration trials; `policy_<method>_<family>[_opt<k>][_lam<x>].json` the tuned parameters; `drift_twin.csv`, `policy_drift_dual.json` and `drift_evaluation.csv` the re-identified models, policies and outcomes of the disease-progression analysis; `fixed_amplitude.csv` the outcomes of the fixed amplitude in the evaluation cycles and in one verification trial (`results/dev/fixed_amplitude_grid.csv` holds the development costs of the candidate amplitudes); `refined_rule.csv` the same for the refined rule (`results/dev/rule_rule2_refined.json` holds its coefficients); and `results/test/traces.csv` the example cycle of Supplementary Fig. S3.

In `results/analysis`, `<cohort>_paired.csv` holds the paired comparisons (`median_diff` is the median of comparator minus configuration, positive values favoring the configuration; `ci_lo`, `ci_hi` the participant-cluster bootstrap 95% CI; `p` the participant-level Wilcoxon p-value; `p_holm` the Holm-adjusted p-value; `frac_better` the share of patients with a lower cost; `r_rb` the matched-pairs rank-biserial correlation), `<cohort>_vs_population.csv` every configuration against the population policy, `<cohort>_summary.csv` cohort medians and means, and `<cohort>_seeds.csv` the comparisons in each evaluation cycle. `twin_accuracy.csv` and `correlation_ci.csv` give the identification accuracy and the Spearman correlations with participant-cluster bootstrap intervals (column `k` is the number of correlations examined in the cohort, written m in the supplementary material), `identifiability.csv` the Spearman correlations between the regret and the identification errors (`rho`, `p`) and, in the rows with the quantity `bound`, the median regret of the patients whose efficacy estimate lies at a bound of the search range (`median_regret`) and of the others (`median_regret_other`), `variance.csv` the intraclass correlations, `replicates.csv` the replicate tunings, `lambda_reweight.csv` the comparison at other energy weights, `sensitivity.csv` the calibration-length and disease-progression analyses, `anchor_sensitivity.*` the anchoring with the exponent of the Duesseldorf recordings alone, and `timing.json` the measured run time. `fixed_amplitude.csv` holds the comparisons with the fixed amplitude (columns as in `<cohort>_paired.csv`, with `mean_lo` and `mean_hi` the bootstrap interval of the mean paired difference, `mean_diff_without_largest` the same mean without the five patients with the largest absolute differences, `largest_in_top_quarter` the number of these patients in the most severely affected quarter and `kept_fixed` the share of patients whose verification kept the fixed amplitude), `refined_rule.csv` the comparisons with the refined rule (same columns) and `refined_rule_summary.csv` the outcomes of each configuration compared there (`J_mean_without_largest` is the mean cost without the patient with the largest cost, `n_zero` and `n_max` the numbers of patients at 0 and 10 mV, `frac_failed` the share of patients whose cost exceeds that of the population policy of the family by more than 0.05, `excess_max` the largest excess, `amplitude_error_<family>` the median distance of the amplitude from that of direct optimization in mV), `severe_participant.csv` the mean paired differences for all patients (`_all`) and without the patients derived from the participant with the highest off-medication severity (`_without`), `severe_participant_grid.csv` the development costs of the constant amplitudes with and without this participant, `fixed_amplitude_severity.csv` the costs and amplitudes in quarters of the off-medication severity (`n_above` is the number of patients whose model-tuned amplitude lies above the population amplitude, `gain_above` and `gain_other` the summed cost reductions of these and of the other patients), `mean_cost.csv` the mean paired differences from the population policy with bootstrap intervals and without the five largest differences, `mean_cost_rule.csv` the same statistics for the calibration-feature rule against the model-tuned policy (`mean_rule` minus `mean_twin`), `family_comparison.csv` the single-threshold and dual-threshold policies against constant amplitudes (`comparator` is the constant amplitude, `trials` and `trials_comparator` the patient trials with which the two policies were obtained, differences are constant amplitude minus threshold policy, other columns as in `fixed_amplitude.csv`), `no_stimulation.csv` every configuration against no stimulation (`n_worse` is the number of patients whose cost exceeds their cost without stimulation by more than 0.05, `n_burden` the number of these whose beta burden alone rose by more than 0.05, `largest` the largest difference of the two costs and `pid_largest` the patient in whom it occurred), `no_stimulation_cases.csv` the patients counted in `n_worse` with their severity off medication, both costs and beta burdens, the root-mean-square amplitude (`amplitude`, mV) and the mean rate of change of the amplitude (`rate`, mV/s), `amplitude_accuracy.csv` the distance of the chosen amplitudes from those of direct optimization (`error_median` and `signed_mean` in mV, `rho` the Spearman correlation, `model_closer` the share of patients for whom the model-tuned amplitude was closer) and `amplitude_accuracy_patients.csv` the amplitudes of every patient.

## Seeds

Virtual cohorts: 20260926 (development), 20260927 (test), 20260928 (resampled), 20260929 (mismatch). Calibration, identification and optimization seeds are derived from these in `scripts/calibrate_twins.py` and `scripts/personalize.py`; replicate calibrations add 20000 per replicate and optimizer replicates 100000. Evaluation cycles: 777, 7771, 7772, 7773 (progression experiment: 778, 7781, 7782, 7783). Verification trials: 1777 (model-tuned and population policy, shared noise) and 1778 (population policy, independent noise). Titration trials: 2001 to 2007. Tuning of the two rules: development seed modulo 100000 plus 61 (probe-ratio rule) and 67 (calibration-feature rule). Disease progression: cohort seed modulo 100000 plus 51 and 52 for the new rest recordings and plus 56 for the tuning. Candidate fixed amplitudes in the development cohort: 3001. Search for the coefficients of the refined rule: 1. Bootstrap resampling: 7.

## Figures and tables

| Output | Script or source |
|---|---|
| Fig. 1 (study design) | `scripts/fig_overview.py` |
| Fig. 2 (model and severity axis) | `scripts/fig_model.py` |
| Fig. 3 (identification accuracy) | `scripts/fig_identification.py`, `scripts/twin_accuracy.py`, `scripts/correlation_ci.py` |
| Fig. 4 (outcomes relative to the population policy) | `scripts/fig_outcomes.py`, `scripts/analyze.py`, `scripts/fixed_amplitude.py`, `scripts/refined_rule.py` |
| Fig. 5 (source of the gain and energy weight) | `scripts/fig_tradeoff.py`, `scripts/amplitude_accuracy.py`, `scripts/fixed_amplitude.py`, `scripts/reliability.py` |
| Table I (configurations) | fixed content of the article |
| Supplementary Fig. S1 (reference states) | `scripts/fig_states.py` |
| Supplementary Fig. S2 (virtual patients against recordings) | `scripts/fig_anchoring.py` |
| Supplementary Fig. S3 (example medication cycle) | `scripts/fig_traces.py` |
| Supplementary Fig. S4 (single-threshold ramps) | `scripts/fig_single_ramp.py` |
| Supplementary Fig. S5 (regret and replicate tunings) | `scripts/fig_reliability.py`, `scripts/reliability.py`, `scripts/correlation_ci.py` |
| Supplementary Fig. S6 (calibration length and disease progression) | `scripts/fig_sensitivity.py` |
| Supplementary Tables S1 to S4 (parameters and search ranges) | `twin/model.py`, `twin/cohort.py`, `twin/study.py`, `twin/rules.py` |
| Supplementary Tables S5 and S6 (fixed amplitude) | `scripts/fixed_amplitude.py` |
| Supplementary Table S7 (accuracy of the chosen amplitudes) | `scripts/amplitude_accuracy.py` |
| Supplementary Table S13 (mean cost) | `scripts/mean_cost.py` |
| Supplementary Tables S15 and S16 (comparison with patient trials) | `results/analysis/<cohort>_paired.csv` from `scripts/analyze.py` |
| Supplementary Table S20 (threshold policies against constant amplitudes) | `scripts/family_comparison.py` |
| Supplementary Table S21 (policies against no stimulation) | `scripts/no_stimulation.py` |
| Supplementary Table S22 (refined calibration-feature rule) | `scripts/refined_rule.py` |
| Supplementary Table S23 (influence of one participant) | `scripts/severe_participant.py` |
| Supplementary Tables S8 to S12, S14 and S17 to S19 | `scripts/report_values.py` from the files in `results/analysis` |
| Statistics in the text | `results/analysis/reported_values.json` (`scripts/report_values.py`), `figures/fig_*_labels.json` and the CSV files in `results/analysis` |

## Checksums

`SHA256SUMS` lists the SHA-256 checksum of every other file of the repository. `python reproduce.py --check` runs the fast path and reports the files that differ from the list. Figure PDFs embed font data of the machine and can differ on another machine; the PNG renderings, the result files and the statistics are expected to be identical.

## Data, license and citation

The Duesseldorf recordings (Rassoulou et al., Sci. Data 11, 889, 2024; OpenNeuro ds004998, CC0) and the Madrid recordings (Pardo-Valencia et al., J. Physiol. 602, 373-395, 2024; Zenodo 10078352, CC BY 4.0) are downloaded by `scripts/download_data.py` and are not part of this repository. The code and the result files are released under the MIT license (`LICENSE`). `CITATION.cff` gives the citation of this repository.
