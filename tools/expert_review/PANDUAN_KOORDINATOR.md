# Endek Expert Review — Koordinator

## Distribusi privat
Kirim hanya Endek_Expert_Review_PRIVATE.zip ke pakar yang berwenang.
Pakar mengekstrak paket, membuka HTML, memakai ID unik (mis. PAKAR-01 dan PAKAR-02), dan mengerjakan secara independen pada perangkat/profil browser terpisah. Jangan kirim draft AI, kunci pemetaan, atau kode koordinator yang membaca kunci.
Aplikasi tidak membutuhkan server. LocalStorage bisa gagal/terhapus; backup JSON harus disimpan setiap sesi. ID bukan autentikasi atau perlindungan kerahasiaan antar pengguna pada perangkat yang sama. Foto ditampilkan maksimal 1200 px; gunakan asli untuk adjudikasi detail.

## Impor hasil (laptop koordinator)
Terima dua CSV dan backup JSON dari setiap pakar. Simpan privat. Dari PowerShell di folder 11_EXPERT_ANNOTATION_APP:
```powershell
python src/import_reviewer_csv.py --morph "D:\lokasi\Endek_PAKAR-01_morphology.csv" --pairs "D:\lokasi\Endek_PAKAR-01_pairs.csv"
```
Ganti path sesuai file yang diterima. Tambahkan --validate-only jika hanya ingin memeriksa format tanpa staging.
Importer memeriksa ID, header, kelengkapan dan pilihan pada baris VERIFIED, hash kunci pemetaan, dan menyimpan salinan CSV asli secara terpisah di REVIEW_INBOX_PRIVATE. Jika dua reviewer atau lebih, laporan PAIRWISE_AGREEMENT.json menghitung persetujuan dan Cohen kappa pada item yang sama-sama dikonfirmasi; kappa dapat tidak terdefinisi jika label konstan. Hasil hanya deklarasi reviewer, belum identitas/keahlian terverifikasi.
Koordinator memverifikasi identitas, provenance dan independensi reviewer, menyelesaikan perbedaan dan mencatat adjudikasi. Jangan langsung menyalin label ke dataset training atau mengadopsi split provisional. Tidak ada promosi label otomatis.

## Reproduksi internal
Sumber di src/; jalankan build_private_package.py di folder asli proyek (membaca dua kunci yang sudah tersedia). smoke_test_app.py menguji paket dengan Chrome headless dan profil sementara; pengujian tidak menyimpan anotasi sintetis ke inbox. Jangan mengulang build setelah distribusi jika kunci pemetaan berubah; buat versi baru secara eksplisit. GitHub hanya memuat kode, panduan, dan receipt; tidak ada foto, CSV pakar, kunci, atau HTML berisi dataset. Untuk reproduksi, salin src ke 11_EXPERT_ANNOTATION_APP/src di root proyek asli, bukan menjalankan builder dari repository export.
