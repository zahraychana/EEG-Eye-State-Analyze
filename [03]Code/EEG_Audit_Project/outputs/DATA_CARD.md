# Data Card: EEG Eye State (versi teraudit)

## Ringkasan
- Sumber: EEG Eye State (UCI), diunggah ulang di Kaggle (ppb00x/eeg-neuroheadset)
- Alat: Emotiv EEG Neuroheadset, 14 sensor, 128 Hz
- Subjek: 1 orang, 1 rekaman kontinu, 117.03 detik, 14,980 baris

## Arti kolom
- 14 kolom kanal: tegangan dalam µV dengan offset sekitar 4.000 µV. Hanya fluktuasinya yang bermakna.
- eye_state: 1 = terbuka, 2 = tertutup (UCI memakai 0/1). Indikator: kelima segmen < 0,6 s berlabel 2;
  laju kandidat kedip 8.9/menit di label 1 vs 1.5/menit di label 2.

## Struktur waktu
- 23 pergantian label, 24 segmen, 19 kejadian fisik.
- Baris yang berdekatan hampir identik (autokorelasi jeda 1 baris = 0.97).

## Kualitas
- 68 baris glitch, 4 di antaranya serentak di >= 10 kanal (kolom glitch_flag).
- Label video tertinggal dari puncak sinyal dahi: median +0.16 s (CI95 +0.12 sampai +0.38 s).

## Cara evaluasi yang dianjurkan
- Jangan membagi data secara acak per baris. Gunakan kolom cv_block_10s atau segment_id sebagai grup.
- Akurasi KNN: acak 0.965, berurutan 0.511, tebak mayoritas 0.551.
- Tugas yang dianjurkan: deteksi kejadian buka/tutup (lihat events.csv), bukan klasifikasi keadaan per baris.

## Keterbatasan
- 1 subjek, 1 sesi, sekitar 2 menit. Tidak untuk klaim generalisasi.
- Informasi yang terbaca berasal dari gerakan mata di sensor dahi, bukan dari aktivitas otak.
- Waktu kejadian dari EEG adalah perkiraan; video asli tidak tersedia.
