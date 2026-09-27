# Quantum Machine Learning for Hydrogen Storage Capacity Prediction in Metal-Organic Frameworks

Clean and reproducible computational workflow accompanying:

**Quantum Machine Learning for Hydrogen Storage Capacity Prediction in Metal-Organic Frameworks: A Comprehensive Benchmark with Noise Analysis and Error Mitigation**

Sasmita Acharya, Ramandeep Singh, and Ashok Kumar  
Department of Physics, Central University of Punjab, Bathinda, India

## Scope

This repository contains the cleaned computational workflow used for the study of quantum machine learning (QML) for hydrogen-storage-property prediction in 98,694 metal-organic frameworks (MOFs).

The workflow covers:

- data preprocessing and leakage-controlled train/validation/test splitting;
- classical regression baselines: SVR, KRR, XGBoost, and Random Forest;
- 5-qubit quantum-kernel regression (QSVR and QKRR);
- hybrid four-qubit QNNs with three variational ansatz designs;
- QLSTM models;
- leakage-controlled QLSTM + Random Forest + Ridge stacking;
- native-gate depolarizing-noise analysis;
- gate-folding zero-noise extrapolation (ZNE);
- common-identity TPS/PS QNN screening;
- manuscript and supplementary figure generation.

## Dataset

The HyMARC dataset is not redistributed in this repository. It should be obtained from the official HyMARC/NIST/ARPA-E source cited in the manuscript.

The study uses five geometric descriptors:

1. crystal density (ρ);
2. void fraction (VF);
3. pore volume (PV);
4. largest cavity diameter (LCD);
5. pore limiting diameter (PLD).

The four prediction targets are GSA, VSA, usable gravimetric uptake (UG), and usable volumetric uptake (UV), under TPS and PS conditions.

## Repository structure

```text
.
├── notebooks/
│   ├── MOF_QML_MASTER_CLEANED.ipynb
│   └── MOF_QML_cleaned_manuscript_figures.ipynb
├── src/
│   ├── MOF_QML_MASTER_CLEANED.py
│   ├── generate_manuscript_figures.py
│   └── FIGURE_MAPPING.txt
├── figures/
│   └── generated figures can be written here
├── results/
│   └── generated numerical results can be stored here
├── docs/
│   └── reproducibility notes
├── requirements.txt
├── .gitignore
├── CITATION.cff
└── README.md
```

## Reproducibility

The master workflow is deliberately organized as:

**Data → Classical ML → Quantum Kernel → QNN → QLSTM → Stacking → Noise → ZNE → Screening → Figures**

The exact 20-run distributions used for boxplots require the saved run-level result files produced by the corresponding training cells. Summary values reported in the manuscript are not used to fabricate individual run-level samples.

## Manuscript figures

The figure workflow is aligned with the manuscript:

- Figure 2 — quantum-kernel and QNN circuits
- Figure 3 — QSVR/QKRR
- Figure 4 — QNN performance
- Figure 5 — QLSTM/QNN comparison
- Figure 6 — stacking
- Figure 7 — native-gate noise
- Figure 8 — Gate-Folding ZNE
- Figure 9 — common-identity screening
- Figure S1 — classical baselines
- Figure S2 — noise/ZNE summary

Figures are saved at publication resolution in PNG, TIFF, and PDF formats.

## Software environment

The workflow is based on Python, PennyLane, PyTorch, scikit-learn, XGBoost, NumPy, pandas, Matplotlib, and related scientific Python packages.

The repository intentionally does not commit local Python environments, caches, datasets, model checkpoints, or generated temporary files.

## Status

**Repository status before publication: PRIVATE**

The repository is intended to be made public after manuscript acceptance, subject to the authors' final decision and journal requirements.

## Citation

Please cite the associated manuscript when using this code. A `CITATION.cff` file is provided for repository citation metadata.

## Contact

Corresponding author: Ashok Kumar  
Department of Physics, Central University of Punjab, Bathinda, India
