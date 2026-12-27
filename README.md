# PromptSpectral-ENP

**Pre-Plating Failure Early Warning for Electroless Nickel Plating on Polyimide Substrates**

This repository provides the official implementation and dataset for pre-plating failure risk prediction of electroless nickel plating (ENP) on polyimide (PI) substrates. By leveraging **PromptSpectral** feature enhancement and a heterogeneous ensemble of **SVC**, **TabICLv2**, and **CatBoost**, the framework enables reliable failure early warning using only pre-plating process parameters under small-sample, cross-source conditions.

---

## Overview

- **Dataset (`PI_nickel_data_filtered.csv`)**: 114 cross-source process records collected across 22 independent source groups (89 plated [78.07%] and 25 unplated [21.93%]). Features cover five pre-plating process stages: *Substrate*, *Pretreatment*, *Activation*, *Bath Formulation*, and *Plating Conditions*.
- **PromptSpectral Module (`process_prompt_spectral.py`)**: Combines ridge-regression cross-modal process prompt mapping, five-stage process association graph harmonic interpolation, and Fourier low-/high-frequency spectral decomposition.
- **Heterogeneous Ensemble**: Weighted fusion of `SVC` (0.20), `TabICLv2` (0.60), and `CatBoost` (0.20), evaluated strictly via **22-source Leave-One-Source-Out (LOSO)** cross-validation with all preprocessing and threshold selection restricted to training folds.

### Key Results (22-Source LOSO Evaluation)

| Metric | Value |
| :--- | :---: |
| Accuracy | **87.72%** |
| Balanced Accuracy | **87.82%** |
| Failure Recall | **88.00%** (22 / 25 failures identified) |
| Failure Warning Threshold | **0.45** (corresponding to 0.55 success threshold) |

---

## Repository Structure

```text
PromptSpectral-ENP/
├── PI_nickel_data_filtered.csv        # Cross-source PI electroless nickel plating dataset (114 records)
├── requirements.txt                   # Python dependencies
├── run_114.py                         # Main evaluation pipeline on the 114-record dataset
├── train_114.py                       # Model training script for the 114-record dataset
├── run_targeted_ablation.py           # Targeted ablation experiments
├── process_prompt_spectral.py         # Core PromptSpectral feature enhancement module
├── process_ablation_features.py       # Feature variants for ablation studies
├── fold_preprocessing.py              # Leak-free fold-level preprocessing
├── pretreatment_features.py           # Pretreatment stage feature engineering
├── solvent_koh_features.py            # Solvent and KOH treatment feature engineering
├── models.py / new_models.py          # Base learners and ensemble definitions
├── tabicl_adapter_estimator.py        # TabICLv2 adapter wrapper
├── tabicl_representation_modules.py   # Representation modules for TabICLv2
├── evaluation.py                      # LOSO cross-validation and metric computation
├── alert_acceptance.py                # Failure early-warning threshold and alert evaluation
├── ni_experiments.py                  # Experimental comparison and benchmark utilities
└── recipe.py                          # Process recipe definitions and utilities
