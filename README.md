# Where Does the 97% Come From? An Audit of the EEG Eye State Dataset

Final Project, Selected Topics in Data Science: **EEG Data Analysis**.

The EEG Eye State dataset is often reported to predict open or closed eyes with about 97% accuracy. We analyse the dataset to find out what makes it so easy to predict, and turn the findings into a reusable audit tool.

## Main findings

| | Hypothesis | Result |
|---|---|---|
| H1 | Leakage | The ~97% comes from shuffling near-identical neighbouring rows. On unseen time, kNN drops from 0.96 to about 0.51. |
| H2 | No brain signal | Occipital alpha (O1/O2) does not differ between eyes open and closed. |
| H3 | Eye movement | The forehead sensors show about 3x more activity at each eye opening or closing. |
| H4 | Label timing | The video labels come late relative to the eye movement, and some events are missed. |

**Proposed tool:** *EEG Eye State Audit Kit*: an eye-event detector, a reusable checking tool (`src/eeg_audit.py`) and an audited release of the data.

## Repository contents

| Path | Content |
|---|---|
| `EEG_Eye_State_Audit.ipynb` | Full analysis: Introduction, Data Description, Exploratory Data Analytics, Discussion, Conclusion |
| `data/eeg-headset.csv` | Dataset (14 EEG channels + eye state, 14,980 rows, 117 s) |
| `figures/` | 17 figures used in the paper and slides |
| `results/` | `results.json` (all key numbers) and `claims.csv` |
| `outputs/` | Audited dataset, eye events, data card and audit report |
| `src/eeg_audit.py` | Audit tool (written by the notebook) |
| `docs/Final_Presentation.pptx` | Final presentation slides |

`figures/`, `results/`, `outputs/` and `src/` are produced by running the notebook.

## How to reproduce

```bash
git clone https://github.com/zahraychana/EEG-Eye-State-Analyze.git
cd EEG-Eye-State-Analyze
pip install -r requirements.txt
jupyter notebook EEG_Eye_State_Audit.ipynb   # then Run All (about 8 minutes)
```

The notebook finds the data in `data/eeg-headset.csv`. On Kaggle, add the dataset as an input and it is found automatically. All randomness uses a fixed seed (`SEED = 42`).

## Data source

- Kaggle: [ppb00x/eeg-neuroheadset](https://www.kaggle.com/datasets/ppb00x/eeg-neuroheadset)
- Original: [UCI Machine Learning Repository, EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) (Rösler & Suendermann, 2013), licence CC BY 4.0

## Links

- Paper (IEEE, Overleaf): *add link*
