# Laporan eeg_audit

- Baris: 14,980; kanal: 14; baris glitch dibersihkan: 68
- Sampling rate: 128 Hz; label positif: 2

| Uji | Angka | Status | Arti |
|---|---|---|---|
| 1. Kebocoran waktu | acak 0.965 vs berurutan 0.511 (mayoritas 0.551) | **BERMASALAH** | Akurasi acak tidak bisa dipercaya; pakai pembagian per blok waktu. |
| 2. Tanda fisiologis | AUC window 0.491, p segmen 0.606 (18 segmen) | **PERLU DIPERIKSA** | Efek fisiologis yang diharapkan tidak terdeteksi; model mungkin membaca hal lain. |
| 3. Sumber sinyal | rasio dahi 3.57x vs belakang 1.20x | **BERMASALAH** | Perubahan didominasi sensor dekat mata (kemungkinan artefak okular). |
| 4. Ketepatan label | median jeda +0.160 s (CI95 +0.117 s sampai +0.371 s, n=14) | **PERLU DIPERIKSA** | Waktu label konsisten bergeser dari kejadian di sinyal. |