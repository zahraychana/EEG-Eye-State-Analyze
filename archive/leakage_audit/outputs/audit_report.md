# eeg_audit report: EEG Eye State (eeg-headset.csv)

| Check | Scope | Status | Value | Meaning |
|---|---|---|---|---|
| glitch | recording | **WARN** | 4 impossible rows | Rows with simultaneous jumps on most channels were interpolated |
| leakage | evaluation | **FAIL** | shuffled 0.965 vs blocked 0.476 | Per-row accuracy depends on shuffling neighbouring samples |
| baseline | evaluation | **FAIL** | blocked 0.490 vs majority 0.542 | An honest model is no better than always predicting the largest class |
| brain_signal | recording | **WARN** | alpha AUC 0.49, segment p 0.606 (18 segments) | Expected occipital alpha effect not found |
| signal_source | recording | **WARN** | frontal x3.6 vs occipital x1.2 at label changes | Eye movement at label changes is the only clear signal |
| label_timing | recording | **WARN** | median delay +0.16 s (95% CI +0.12 to +0.38, n=14) | Label times are consistently shifted from the eye events |