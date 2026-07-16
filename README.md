# Who Intends to Vote?

An explainable machine learning analysis of voting propensity in the 2024 European Parliament elections.

Code accompanying the master's thesis of the same name (NOVA Information Management School, Universidade Nova de Lisboa), supervised by Carina Albuquerque.

## What this is

The thesis asks which sociodemographic and attitudinal features predict a high self-reported propensity to vote in European Parliament elections, and uses SHAP to read the answer off a gradient-boosted model rather than a pre-specified functional form. It draws on Eurobarometer 101.1, a probability survey of 26,405 respondents fielded across all 27 member states in February–March 2024, four months before the June vote.

Headline result: LightGBM reaches Macro-F1 0.805 and AUC 0.922 on a held-out test set. TreeSHAP places past voting behaviour first, interest in the elections second, perceived importance of EU membership third and country of residence fourth. Age, education and social class — which the turnout literature treats as among its most robust correlates — contribute little once attitudes are in the model.

The attributions describe the model, not the electorate. They identify predictive associations, not causal effects.

## The data is not here

Eurobarometer 101.1 is distributed by GESIS under a registration requirement and cannot be redistributed. Download study **ZA8841** (`ZA8841_v1-0-0.sav`) from [search.gesis.org](https://search.gesis.org) and place it at `data/ZA8841_v1-0-0.sav`, or point `EB_SAV` at it:

```bash
export EB_SAV=/path/to/ZA8841_v1-0-0.sav
```

## Running

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

Run `eda_qa20.ipynb` first, then `modeling_qa20.ipynb`. Figures are written to `figures/`.

Both notebooks are committed with their outputs, so every table and figure can be read without running anything.

**To read them in a browser, without cloning:**

- [Modelling pipeline](https://tho-gms.github.io/ep-voting-propensity/html/modeling_qa20.html) — the tables and figures of Chapter 4 and Appendix A, next to the code
- [Exploratory analysis](https://tho-gms.github.io/ep-voting-propensity/html/eda_qa20.html)

GitHub renders `notebooks/modeling_qa20.ipynb` directly, but `eda_qa20.ipynb` is 2.7 MB and exceeds the size at which that rendering stops working, so the links above are the reliable way in.

A global seed of 42 is set across data partitioning, model estimation and the Optuna sampler. The tuning cell (100 trials × 10 folds, with early stopping) is the slow one and dominates the runtime.

## Notebooks

**`eda_qa20.ipynb`** — missingness, the QA20 distribution, class balance, cross-country variation, correlation structure.

**`modeling_qa20.ipynb`** — the full pipeline. Every number below was reproduced exactly by a clean run of this notebook, including the Optuna search, which recovered the same hyperparameters:

| Section | Reproduces |
|---|---|
| 4. Choosing the encoding scheme | Table A.4 |
| 6. Model comparison | Table 4.1 |
| 7. Hyperparameter tuning | Table 3.2 |
| 8. Final model and test evaluation | Tables 4.2–4.3, Figure 4.1 |
| 9. SHAP attributions | Table 4.4, Figures 4.2–4.3 |
| 10. Attribution uncertainty | Table A.2 |
| 11. Sensitivity: dropping past voting | Table 4.5, Figure 4.4 |
| 13. Leave-one-country-out validation | Table A.3 |

## Two decisions worth flagging

**No SMOTE.** The class imbalance is roughly 3.3-to-1. An earlier version of this work used synthetic oversampling and it was removed: SMOTE interpolates between neighbouring rows in feature space, which is meaningful for continuous measurements and meaningless when 27 of 30 features are categorical survey responses. Averaging the country codes of a Portuguese and a Polish respondent yields a country that does not exist. Section 12 of the modelling notebook reverts both choices and re-reads the attribution: gender climbs from eleventh to fifth, on the back of a 1.3-point difference in the raw response rates. The pipeline that preceded the corrections, which also tuned under its own settings, had it fourth.

**Encoding follows measurement level.** Label-encoding every categorical feature asserts an ordering the survey does not have. Nominal features (gender, occupation, country, electoral knowledge) are declared as native LightGBM categoricals; ordinal features keep their integer codes, where the ordering is real. Section 4 compares three schemes and finds them within noise of each other on performance — the choice is made on principle, not on the metric.

## Environment

Python 3.12.2. See `requirements.txt` for pinned versions.

## Licence

Code released under the MIT Licence. The Eurobarometer data is subject to GESIS terms and is not covered by it.
