"""
eeg_audit: empat uji cepat sebelum mempercayai akurasi model pada data EEG deret waktu
dengan label keadaan (misalnya mata terbuka/tertutup).

Pemakaian singkat:
    import pandas as pd, eeg_audit
    df = pd.read_csv('eeg-headset.csv')
    rep = eeg_audit.run_audit(df, label_col='eye_state', fs=128,
                              front=['AF3', 'AF4', 'F7', 'F8'], back=['O1', 'O2'], positive_label=2)
    print(rep['markdown'])
"""
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__version__ = '0.1.0'


def clean_glitches(X, z_thr=10.0):
    """Ganti titik dengan robust z-score > z_thr menggunakan interpolasi linier per kanal."""
    X = np.asarray(X, float)
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0)
    mad[mad == 0] = 1e-12
    bad = np.abs(X - med) / mad > z_thr
    Xc, idx = X.copy(), np.arange(len(X))
    for j in range(X.shape[1]):
        b = bad[:, j]
        if b.any() and (~b).any():
            Xc[b, j] = np.interp(idx[b], idx[~b], X[~b, j])
    return Xc, bad


def _segments(y):
    trans = np.flatnonzero(np.diff(y) != 0) + 1
    return trans, np.r_[0, trans, len(y)]


def _knn_acc(X, y, splits, k=5):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
    pred = np.empty_like(y)
    for tr, te in splits:
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return accuracy_score(y, pred)


def leakage_test(X, y, n_folds=10, seed=42, tol=0.10):
    acc_r = _knn_acc(X, y, KFold(n_folds, shuffle=True, random_state=seed).split(X))
    acc_b = _knn_acc(X, y, KFold(n_folds, shuffle=False).split(X))
    maj = pd.Series(y).value_counts(normalize=True).max()
    gap = acc_r - acc_b
    return {'uji': '1. Kebocoran waktu', 'angka': f'acak {acc_r:.3f} vs berurutan {acc_b:.3f} (mayoritas {maj:.3f})',
            'status': 'BERMASALAH' if gap > tol else 'AMAN',
            'arti': 'Akurasi acak tidak bisa dipercaya; pakai pembagian per blok waktu.' if gap > tol
            else 'Tidak ada tanda kebocoran besar.',
            'acc_acak': acc_r, 'acc_berurutan': acc_b, 'mayoritas': maj}


def physiology_test(X, y, fs, ch_idx, positive_label, band=(8, 13), win_s=1.0, step_s=0.25,
                    margin_s=0.25, n_perm=5000, seed=42):
    _, bounds = _segments(y)
    win, step, margin = int(win_s * fs), int(step_s * fs), int(margin_s * fs)
    starts, labs, segs = [], [], []
    for k in range(len(bounds) - 1):
        for s in range(bounds[k] + margin, bounds[k + 1] - margin - win + 1, step):
            starts.append(s); labs.append(y[s]); segs.append(k)
    starts, labs, segs = map(np.array, (starts, labs, segs))
    W = np.stack([X[s:s + win][:, ch_idx] for s in starts])
    W = W - W.mean(axis=1, keepdims=True)
    f, P = signal.welch(W, fs=fs, nperseg=win, axis=1)
    rel = (P[:, (f >= band[0]) & (f <= band[1])].sum(1) / P[:, (f >= 1) & (f <= 30)].sum(1)).mean(axis=1)
    auc = roc_auc_score(labs == positive_label, rel)
    useg = np.unique(segs)
    sv = np.array([rel[segs == s].mean() for s in useg])
    sl = np.array([labs[segs == s][0] for s in useg]) == positive_label
    obs = sv[sl].mean() - sv[~sl].mean()
    r = np.random.default_rng(seed)
    perm = np.array([(lambda L: sv[L].mean() - sv[~L].mean())(r.permutation(sl)) for _ in range(n_perm)])
    p = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)
    ok = p < 0.05 and auc > 0.6
    return {'uji': '2. Tanda fisiologis', 'angka': f'AUC window {auc:.3f}, p segmen {p:.3f} ({len(useg)} segmen)',
            'status': 'AMAN' if ok else 'PERLU DIPERIKSA',
            'arti': 'Efek fisiologis yang diharapkan muncul.' if ok
            else 'Efek fisiologis yang diharapkan tidak terdeteksi; model mungkin membaca hal lain.',
            'auc': auc, 'p': p}


def source_test(X, y, fs, front_idx, back_idx, band=(0.5, 8), half_win_s=0.5, far_s=1.0, warn_ratio=1.5):
    b, a = signal.butter(2, band, btype='band', fs=fs)
    env = np.abs(signal.filtfilt(b, a, X, axis=0))
    trans, _ = _segments(y)
    idx = np.arange(len(y))
    pos = np.searchsorted(trans, idx)
    dist = np.minimum(np.abs(idx - trans[np.clip(pos - 1, 0, len(trans) - 1)]),
                      np.abs(trans[np.clip(pos, 0, len(trans) - 1)] - idx))
    far = env[dist > far_s * fs].mean(axis=0)
    hw = int(half_win_s * fs)
    ratio = np.median(np.stack([env[max(0, t - hw):t + hw].mean(axis=0) / far for t in trans]), axis=0)
    rf, rb = ratio[front_idx].mean(), ratio[back_idx].mean()
    bad = rf / rb > warn_ratio
    return {'uji': '3. Sumber sinyal', 'angka': f'rasio dahi {rf:.2f}x vs belakang {rb:.2f}x',
            'status': 'BERMASALAH' if bad else 'AMAN',
            'arti': 'Perubahan didominasi sensor dekat mata (kemungkinan artefak okular).' if bad
            else 'Perubahan tidak didominasi sensor dekat mata.',
            'rasio_dahi': rf, 'rasio_belakang': rb}


def label_timing_test(X, y, fs, front_idx, band=(0.5, 8), search_s=0.75, smooth_s=0.125,
                      min_seg_s=0.6, n_boot=5000, seed=42):
    b, a = signal.butter(2, band, btype='band', fs=fs)
    env = np.abs(signal.filtfilt(b, a, X[:, front_idx], axis=0))
    comp = (env / np.median(env, axis=0)).mean(axis=1)
    k = max(1, int(smooth_s * fs))
    comp = np.convolve(comp, np.ones(k) / k, mode='same')
    trans, bounds = _segments(y)
    short = np.diff(bounds) / fs < min_seg_s
    sr = int(search_s * fs)
    lags = []
    for i, t in enumerate(trans):
        if short[i] or short[i + 1]:
            continue
        lo, hi = max(0, t - sr), min(len(y), t + sr)
        lags.append((t - (lo + int(np.argmax(comp[lo:hi])))) / fs)
    lags = np.array(lags)
    r = np.random.default_rng(seed)
    bs = np.median(lags[r.integers(0, len(lags), (n_boot, len(lags)))], axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    shifted = lo > 0 or hi < 0
    return {'uji': '4. Ketepatan label', 'angka': f'median jeda {np.median(lags):+.3f} s (CI95 {lo:+.3f} s sampai {hi:+.3f} s, n={len(lags)})',
            'status': 'PERLU DIPERIKSA' if shifted else 'AMAN',
            'arti': 'Waktu label konsisten bergeser dari kejadian di sinyal.' if shifted
            else 'Tidak ada pergeseran waktu label yang konsisten.',
            'median_jeda': float(np.median(lags)), 'ci': (lo, hi)}


def run_audit(df, label_col, fs, front, back, positive_label, clean=True):
    channels = [c for c in df.columns if c != label_col]
    X = df[channels].to_numpy(float)
    y = df[label_col].to_numpy()
    n_bad = 0
    if clean:
        X, bad = clean_glitches(X)
        n_bad = int(bad.any(axis=1).sum())
    fi = [channels.index(c) for c in front]
    bi = [channels.index(c) for c in back]
    res = [leakage_test(X, y), physiology_test(X, y, fs, bi, positive_label),
           source_test(X, y, fs, fi, bi), label_timing_test(X, y, fs, fi)]
    table = pd.DataFrame([{k: r[k] for k in ('uji', 'angka', 'status', 'arti')} for r in res])
    lines = ['# Laporan eeg_audit', '', f'- Baris: {len(df):,}; kanal: {len(channels)}; baris glitch dibersihkan: {n_bad}',
             f'- Sampling rate: {fs} Hz; label positif: {positive_label}', '',
             '| Uji | Angka | Status | Arti |', '|---|---|---|---|']
    lines += [f"| {r['uji']} | {r['angka']} | **{r['status']}** | {r['arti']} |" for r in res]
    return {'tabel': table, 'detail': res, 'markdown': '\n'.join(lines)}
