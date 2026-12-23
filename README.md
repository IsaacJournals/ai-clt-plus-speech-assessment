# AI-CLT+: speech assessment and adaptive feedback on SpeechOcean762

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25552436.svg)](https://doi.org/10.5281/zenodo.25552436)

Archived at Zenodo: https://doi.org/10.5281/zenodo.25552436 (version 1.0.0).

Code and result tables for the manuscript *AI-CLT+: An Explainable Self-Supervised Speech Assessment and Adaptive-Feedback Framework for Communicative English Language Teaching* (Journal of Engineering Education Transformations, under review).

The study compares four engines for predicting five human-rated speaking dimensions (accuracy, completeness, fluency, prosody and an overall score) on the public SpeechOcean762 corpus: Ridge regression and Random Forest on 90 acoustic features, frozen WavLM-Base+ embeddings with a multi-output ExtraTrees regressor (the adopted engine), and an end-to-end fine-tuned WavLM model. The adopted engine's five scores drive a rule-based feedback layer and an adaptive task-difficulty index.

## Contents

| Path | What it is |
|---|---|
| `notebook/AI_CLT_SpeechOcean762_Q1_Full_Colab.ipynb` | Original Colab notebook (Tesla T4) that produced the submitted results, with its saved outputs |
| `revision/meta.py` | Builds the utterance table from the corpus (`meta.csv`) and the five-dimension descriptive statistics (Table II) |
| `revision/emb.py` | Extracts frozen WavLM-Base+ mean+SD embeddings (CPU) |
| `revision/feats.py` | Extracts the 90 acoustic features used by the classical baselines |
| `revision/analysis.py` | Re-runs the adopted engine and the baselines, then the revision analyses: adaptive feedback with the ExtraTrees engine, bootstrap and speaker-cluster bootstrap CIs, subgroup results, speaker-level paired Wilcoxon tests, surrogate permutation analysis, seed sensitivity and speaker-grouped 5-fold CV |
| `results/` | All result tables (`R_*.csv`, `R_summary*.json`), the descriptive statistics and Fig. 6 |

## Reproducing the revision analyses

```bash
pip install librosa soundfile scikit-learn scipy pandas matplotlib torch transformers joblib
wget https://www.openslr.org/resources/101/speechocean762.tar.gz && tar xzf speechocean762.tar.gz
export SO762_ROOT=$PWD/speechocean762
cd results   # scripts read and write files in the working directory

python ../revision/meta.py          # -> meta.csv, Table_02_full_descriptives.csv
python ../revision/emb.py           # -> wavlm_emb.npz      (about 30 min on 2 CPU cores)
python ../revision/feats.py         # -> acoustic_features.csv (about 10 min on 2 CPU cores)
python ../revision/analysis.py et     # adopted-engine analyses -> results/R_ET_*.csv, R_summary.json
python ../revision/analysis.py feats  # baselines, speaker-level tests, surrogate -> R_RF_*, R_Ridge_*, R_speaker_level_tests.csv
```

All random seeds are fixed (42, plus seeds 0, 1, 7, 123 and 2024 for the seed-sensitivity check). The CPU re-run reproduces the submitted Table V metrics to within 0.001 for the adopted engine and within 0.004 for the classical baselines.

## Data

SpeechOcean762 is available from OpenSLR (resource SLR101, https://www.openslr.org/101/) under CC BY 4.0, and from its authors at https://github.com/jimbozhang/speechocean762. The pretrained encoder is https://huggingface.co/microsoft/wavlm-base-plus. Audio, embeddings and trained models are not redistributed here; they can be regenerated with the scripts above.

## Licence

MIT (see `LICENSE`).
