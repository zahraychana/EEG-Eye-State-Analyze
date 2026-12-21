# What Can a 14-Channel EEG Headset Read? Eye Events at the Forehead, No Berger Effect at the Back

Final Project, Selected Topics in Data Science: **EEG Data Analysis** (Group 4, Institut Teknologi Sepuluh Nopember).

We analyse one public recording from an Emotiv EPOC headset (14 channels, 128 Hz, 117 s, labelled "eyes open" or "eyes closed"). The main question is which visual information this headset can read, and from which part of the head.

## Main findings

We fixed four hypotheses before the analysis. The order follows the analysis: the forehead first, then the back of the head, then the indices built on these rhythms.

| | Hypothesis | Region | Result |
|---|---|---|---|
| H1 | Eye-state changes are strongest at the forehead sensors | Forehead | **Supported.** Forehead sensors jump 2.9-3.7× at each change, O1/O2 only 1.0-1.2×. AF3 alone separates changes from calm moments (AUC 0.97). |
| H2 | The forehead also tells steady open eyes from steady closed eyes | Forehead | **Not supported.** When the eyes stay still, open and closed look the same (all Holm p = 1.00). |
| H3 | Alpha at O1/O2 is higher with eyes closed (Berger effect) | Back of head | **Not supported.** Closed/open alpha ratio is 0.85 at O1 and 1.02 at O2. A positive control shows the test would catch a two-fold rise. |
| H4 | Alertness and feeling indices change over time or with eye state | Whole head | **Not supported.** The indices do not react, and without labels they remain proxies. |

In short, the headset reads eye events at the forehead, but in this recording it does not yet read vision at the back of the head.

## Repository contents

| Path | Content |
|---|---|
| `visual_system/EEG_Visual_System.ipynb` | Main analysis notebook (in Indonesian), from device identification to conclusions |
| `visual_system/figures/` | The 10 figures produced by the notebook |
| `visual_system/hasil_angka_kunci.json` | All key numbers, computed by the notebook |
| `data/eeg-headset.csv` | Dataset (14 EEG channels + eye state, 14,980 rows, 117 s) |
| `docs/EEG_Visual_System_PPT.pptx` / `.pdf` | Final presentation slides |
| `archive/leakage_audit/` | Earlier version of the project (leakage audit of the same dataset), kept for reference |

## How to reproduce

```bash
git clone https://github.com/zahraychana/EEG-Eye-State-Analyze.git
cd EEG-Eye-State-Analyze
pip install -r requirements.txt
cd visual_system
jupyter notebook EEG_Visual_System.ipynb   # then Run All (about 1 minute)
```

The notebook finds the data in `../data/eeg-headset.csv`. On Kaggle, add the dataset as an input and the notebook finds it there.

## Data source

- Kaggle: [ppb00x/eeg-neuroheadset](https://www.kaggle.com/datasets/ppb00x/eeg-neuroheadset)
- Original: [UCI Machine Learning Repository, EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) (Rösler & Suendermann, 2013), licence CC BY 4.0

## Limitations

The data come from one person and 117 seconds, so the results are a case study. The recording conditions are not documented, and the video labels lag the EEG by 0.1-0.4 s.
