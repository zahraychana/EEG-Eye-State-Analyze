"""
eeg_audit: checks to run on a labelled, time-ordered EEG recording before trusting an eye-state accuracy number.

Usage:
    import pandas as pd, eeg_audit
    df = pd.read_csv("eeg-headset.csv")
    report = eeg_audit.audit(df, label_col="eye_state", fs=128, closed_label=2)
    print(eeg_audit.to_markdown(report))

Statuses: PASS (no problem found), INFO (expected property, no action needed), WARN (needs attention),
FAIL (the evaluation is not trustworthy), SKIP (check not applicable).
"""
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__version__ = "0.3.0"
DEFAULT_FRONTAL = ("AF3", "AF4", "F7", "F8")
DEFAULT_OCCIPITAL = ("O1", "O2")
BANDS = ((1, 3.9), (4, 7.9), (8, 13), (14, 30))


# ----------------------------------------------------------------------------- helpers
def clean_glitches(X, abs_uV=500.0, min_frac=0.5):
    """Interpolate physically impossible rows only: at least `min_frac` of the channels deviate more than
    `abs_uV` from their median at the same instant. Large single-channel deflections (blinks) are kept."""
    X = np.asarray(X, float)
    med = np.median(X, axis=0)
    rows = (np.abs(X - med) > abs_uV).sum(axis=1) >= int(np.ceil(min_frac * X.shape[1]))
    Xc, idx = X.copy(), np.arange(len(X))
    if rows.any() and (~rows).any():
        for j in range(X.shape[1]):
            Xc[rows, j] = np.interp(idx[rows], idx[~rows], X[~rows, j])
    return Xc, rows


def segments(y):
    """Indices of label changes and segment boundaries."""
    trans = np.flatnonzero(np.diff(y) != 0) + 1
    return trans, np.r_[0, trans, len(y)]


def blocked_splits(n, k=10, gap=0):
    """k contiguous time blocks; `gap` samples are dropped from training on each side of the test block."""
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        test = np.arange(edges[i], edges[i + 1])
        train = np.r_[0:max(0, edges[i] - gap), min(n, edges[i + 1] + gap):n]
        yield train, test


def _pooled_accuracy(model, X, y, splits):
    pred = np.empty_like(y)
    for tr, te in splits:
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return float(np.mean(pred == y))


def windows(y, fs, win_s=1.0, step_s=0.25, margin_s=0.25):
    """Windows lying entirely inside one segment, at least `margin_s` away from its boundaries."""
    _, bounds = segments(y)
    win, step, margin = int(win_s * fs), int(step_s * fs), int(margin_s * fs)
    starts, labs, segs = [], [], []
    for k in range(len(bounds) - 1):
        for s in range(bounds[k] + margin, bounds[k + 1] - margin - win + 1, step):
            starts.append(s); labs.append(y[s]); segs.append(k)
    return np.array(starts), np.array(labs), np.array(segs), win


def band_features(X, starts, win, fs):
    """Welch spectra of each window and log band power (bands x channels)."""
    W = np.stack([X[s:s + win] for s in starts])
    W = W - W.mean(axis=1, keepdims=True)
    f, P = signal.welch(W, fs=fs, nperseg=win, axis=1)
    feats = np.concatenate([np.log10(P[:, (f >= lo) & (f <= hi)].sum(1)) for lo, hi in BANDS], axis=1)
    return f, P, feats


def envelope(X, fs, band=(0.5, 8)):
    """Rectified 0.5-8 Hz activity: the band of blinks and eye movements."""
    b, a = signal.butter(2, band, btype="band", fs=fs)
    return np.abs(signal.filtfilt(b, a, X, axis=0))


def transition_ratio(env, trans, fs, half_s=0.5, far_s=1.0):
    """Median over transitions of (activity within +-half_s of the transition / activity far from any transition)."""
    idx = np.arange(len(env))
    pos = np.searchsorted(trans, idx)
    dist = np.minimum(np.abs(idx - trans[np.clip(pos - 1, 0, len(trans) - 1)]),
                      np.abs(trans[np.clip(pos, 0, len(trans) - 1)] - idx))
    far = env[dist > far_s * fs].mean(axis=0)
    hw = int(half_s * fs)
    return np.median(np.stack([env[max(0, t - hw):t + hw].mean(axis=0) / far for t in trans]), axis=0)


def _result(check, scope, status, value, message):
    return {"check": check, "scope": scope, "status": status, "value": value, "message": message}


# ----------------------------------------------------------------------------- checks
def check_glitch(rows):
    n = int(np.sum(rows))
    return _result("glitch", "recording", "WARN" if n else "PASS", f"{n} impossible rows",
                   "Rows with simultaneous jumps on most channels were interpolated" if n else "No impossible rows")


def check_leakage(X, y, fs, k=10, gap_s=1.0):
    """Per-row pipeline (as in most tutorials): shuffled vs time-blocked accuracy."""
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    shuffled = _pooled_accuracy(model, X, y, KFold(k, shuffle=True, random_state=42).split(X))
    blocked = _pooled_accuracy(model, X, y, blocked_splits(len(y), k, int(gap_s * fs)))
    diff = shuffled - blocked
    status = "FAIL" if diff > 0.10 else "WARN" if diff > 0.05 else "PASS"
    msg = ("Per-row accuracy depends on shuffling neighbouring samples" if status != "PASS"
           else "Shuffled and time-blocked accuracy agree")
    return _result("leakage", "evaluation", status, f"shuffled {shuffled:.3f} vs blocked {blocked:.3f}", msg)


def check_baseline(X, y, fs, k=5, margin=0.05):
    """Honest model: 1 s non-overlapping windows, log band power, logistic regression, time-blocked folds."""
    starts, labs, _, win = windows(y, fs, step_s=1.0)
    feats = band_features(X, starts, win, fs)[2]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    acc = _pooled_accuracy(model, feats, labs, blocked_splits(len(labs), k, 1))
    majority = np.bincount(labs).max() / len(labs)
    status = "FAIL" if acc <= majority else "WARN" if acc < majority + margin else "PASS"
    msg = {"FAIL": "An honest model is no better than always predicting the largest class",
           "WARN": "An honest model is barely above the largest class",
           "PASS": "An honest model beats the largest class"}[status]
    return _result("baseline", "evaluation", status, f"blocked {acc:.3f} vs majority {majority:.3f}", msg)


def check_brain_signal(X, y, fs, channels, closed_label, occipital=DEFAULT_OCCIPITAL, n_perm=5000, seed=42):
    """Relative alpha (8-13 Hz) at occipital channels: window AUC and a segment-level permutation test."""
    oc = [channels.index(c) for c in occipital if c in channels]
    if not oc or closed_label is None:
        return _result("brain_signal", "recording", "SKIP", "-", "Needs occipital channels and the closed label")
    starts, labs, segs, win = windows(y, fs)
    f, P, _ = band_features(X[:, oc], starts, win, fs)
    rel = (P[:, (f >= 8) & (f <= 13)].sum(1) / P[:, (f >= 1) & (f <= 30)].sum(1)).mean(axis=1)
    closed = labs == closed_label
    auc = roc_auc_score(closed, rel)
    useg = np.unique(segs)
    sv = np.array([rel[segs == s].mean() for s in useg])
    sl = np.array([closed[segs == s][0] for s in useg])
    obs = sv[sl].mean() - sv[~sl].mean()
    r = np.random.default_rng(seed)
    perm = np.array([(lambda L: sv[L].mean() - sv[~L].mean())(r.permutation(sl)) for _ in range(n_perm)])
    p = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)
    ok = p < 0.05 and auc > 0.6
    msg = "Occipital alpha rises with eyes closed" if ok else "Expected occipital alpha effect not found"
    return _result("brain_signal", "recording", "PASS" if ok else "WARN",
                   f"alpha AUC {auc:.2f}, segment p {p:.3f} ({len(useg)} segments)", msg)


def check_signal_source(X, y, fs, channels, brain_status, frontal=DEFAULT_FRONTAL, occipital=DEFAULT_OCCIPITAL):
    """Frontal (eye) activity at label changes. Expected in any eye-state recording, so it is only a warning
    when the brain signal is missing, i.e. when eye movement is the only thing a model can learn."""
    fr = [channels.index(c) for c in frontal if c in channels]
    oc = [channels.index(c) for c in occipital if c in channels]
    trans, _ = segments(y)
    if not fr or not oc or len(trans) == 0:
        return _result("signal_source", "recording", "SKIP", "-", "Needs frontal and occipital channels and label changes")
    ratio = transition_ratio(envelope(X[:, fr + oc], fs), trans, fs)
    rf, ro = ratio[:len(fr)].mean(), ratio[len(fr):].mean()
    value = f"frontal x{rf:.1f} vs occipital x{ro:.1f} at label changes"
    if not (rf > 2 and rf > 1.5 * ro):
        return _result("signal_source", "recording", "PASS", value, "No dominant eye-movement activity at label changes")
    if brain_status == "PASS":
        return _result("signal_source", "recording", "INFO", value, "Eye movement at label changes, alongside a brain signal")
    return _result("signal_source", "recording", "WARN", value, "Eye movement at label changes is the only clear signal")


def check_label_timing(X, y, fs, channels, frontal=DEFAULT_FRONTAL, search_s=0.75, smooth_s=0.125,
                       min_seg_s=0.6, min_shift_s=0.05, n_boot=10000, seed=42):
    """Label times vs the frontal activity peak. WARN when the 95% CI of the median delay excludes 0 and the
    median exceeds `min_shift_s` (about one video frame)."""
    fr = [channels.index(c) for c in frontal if c in channels]
    trans, bounds = segments(y)
    if not fr or len(trans) == 0:
        return _result("label_timing", "recording", "SKIP", "-", "Needs frontal channels and label changes")
    env = envelope(X[:, fr], fs)
    if transition_ratio(env, trans, fs).mean() < 1.5:
        return _result("label_timing", "recording", "SKIP", "-", "No clear eye-movement events to align labels against")
    comp = (env / np.median(env, axis=0)).mean(axis=1)
    k = max(1, int(smooth_s * fs))
    comp = np.convolve(comp, np.ones(k) / k, mode="same")
    short = np.diff(bounds) / fs < min_seg_s
    sr = int(search_s * fs)
    lags = np.array([(t - (max(0, t - sr) + int(np.argmax(comp[max(0, t - sr):min(len(y), t + sr)])))) / fs
                     for i, t in enumerate(trans) if not (short[i] or short[i + 1])])
    if not len(lags):
        return _result("label_timing", "recording", "SKIP", "-", "No transitions away from very short segments")
    r = np.random.default_rng(seed)
    bs = np.median(lags[r.integers(0, len(lags), (n_boot, len(lags)))], axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    shifted = (lo > 0 or hi < 0) and abs(np.median(lags)) >= min_shift_s
    return _result("label_timing", "recording", "WARN" if shifted else "PASS",
                   f"median delay {np.median(lags):+.2f} s (95% CI {lo:+.2f} to {hi:+.2f}, n={len(lags)})",
                   "Label times are consistently shifted from the eye events" if shifted else "No consistent label shift")


def audit(df, label_col, fs, closed_label=None, frontal=DEFAULT_FRONTAL, occipital=DEFAULT_OCCIPITAL,
          evaluation=True):
    """Run all checks. `df` holds the EEG channels and one label column, in time order.
    evaluation=False skips the two model-based checks (leakage, baseline), which take most of the time."""
    channels = [c for c in df.columns if c != label_col]
    X, rows = clean_glitches(df[channels].to_numpy(float))
    y = df[label_col].to_numpy()
    brain = check_brain_signal(X, y, fs, channels, closed_label, occipital)
    results = [check_glitch(rows)]
    if evaluation:
        results += [check_leakage(X, y, fs), check_baseline(X, y, fs)]
    results += [brain, check_signal_source(X, y, fs, channels, brain["status"], frontal, occipital),
                check_label_timing(X, y, fs, channels, frontal)]
    return pd.DataFrame(results)


def to_markdown(report, title="eeg_audit report"):
    lines = [f"# {title}", "", "| Check | Scope | Status | Value | Meaning |", "|---|---|---|---|---|"]
    lines += [f"| {r.check} | {r.scope} | **{r.status}** | {r.value} | {r.message} |" for r in report.itertuples()]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- synthetic recordings
def make_synthetic(fs=128, duration_s=120, seed=0, brain_signal=True, eye_events=False,
                   label_delay_s=0.0, n_glitches=0, eye_uV=80.0, glitch_uV=5000.0, channels=None):
    """Synthetic recording with known properties.
    brain_signal : eyes closed doubles occipital/parietal 10 Hz alpha (the Berger effect).
    eye_events   : eye-movement deflections at the frontal channels at every true eye-state change,
                   plus spontaneous blinks while the eyes are open (about 6 per minute of open eyes).
    label_delay_s: labels are written this many seconds after the true change.
    n_glitches   : rows with a simultaneous jump on every channel.
    eye_uV       : height of the eye-movement deflection at a change (blinks are 0.75 x this height).
    glitch_uV    : height of each glitch jump."""
    channels = channels or ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    lab, cur = [], 1
    while len(lab) < n:
        lab += [cur] * int(rng.uniform(3, 12) * fs); cur = 3 - cur
    y_true = np.array(lab[:n]); t = np.arange(n) / fs
    b, a = signal.butter(2, 30, fs=fs)
    X = 4200 + 10 * signal.lfilter(b, a, rng.standard_normal((n, len(channels))), axis=0)
    amp = np.where(y_true == 2, 6.0, 3.0) if brain_signal else np.full(n, 4.5)
    for c, w in {"O1": 1.0, "O2": 1.0, "P7": 0.6, "P8": 0.6}.items():
        if c in channels:
            X[:, channels.index(c)] += w * amp * np.sin(2 * np.pi * 10 * t + np.cumsum(rng.normal(0, 0.05, n)))
    if eye_events:
        fr = [channels.index(c) for c in DEFAULT_FRONTAL if c in channels]
        trans = np.flatnonzero(np.diff(y_true)) + 1
        blinks = [s for s in rng.choice(n, int(duration_s / 5), replace=False) if y_true[s] == 1]
        for s, height in [(s, eye_uV) for s in trans] + [(s, 0.75 * eye_uV) for s in blinks]:
            ii = np.arange(max(0, s - fs // 2), min(n, s + fs // 2))
            X[np.ix_(ii, fr)] += (height * np.exp(-0.5 * ((ii - s) / (fs / 12)) ** 2))[:, None]
    y = y_true.copy()
    d = int(round(label_delay_s * fs))
    if d > 0:
        y = np.r_[np.repeat(y_true[0], d), y_true[:-d]]
    if n_glitches:
        X[rng.choice(np.arange(fs, n - fs), n_glitches, replace=False)] += glitch_uV
    df = pd.DataFrame(X, columns=channels)
    df["eye_state"] = y
    return df
