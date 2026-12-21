# Proyek Akhir: Menyelesaikan Permasalahan Jaya Jaya Institut

- Nama: Zahwa Annisa Hendajani
- Email: zahwannisa444@gmail.com
- Id Dicoding: zahwannisa444

## Business Understanding

Jaya Jaya Institut adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan telah meluluskan banyak alumni berreputasi baik. Namun, cukup banyak mahasiswa yang tidak menyelesaikan studinya (dropout). Institusi ingin mendeteksi mahasiswa yang berisiko dropout agar dapat diberi bimbingan khusus.

### Permasalahan Bisnis

1. Faktor apa saja yang paling berhubungan dengan dropout?
2. Kelompok mahasiswa dan program studi mana yang paling rentan dropout?
3. Bagaimana institusi dapat memantau performa mahasiswa secara berkelanjutan?
4. Bagaimana institusi dapat mendeteksi mahasiswa berisiko dropout?

### Cakupan Proyek

- Data understanding, data preparation, dan EDA untuk mengidentifikasi faktor yang berhubungan dengan dropout.
- Dashboard bisnis untuk memantau dropout dan performa mahasiswa.
- Pemodelan klasifikasi Dropout vs Graduate; status Enrolled tidak digunakan sebagai label karena belum final, tetapi diprediksi terpisah sebagai kelompok masa depan.
- Evaluasi model dan prototype Streamlit untuk prediksi per mahasiswa serta prediksi massal lewat CSV.
- Batasan: fitur model mencakup hasil semester 1 dan 2, sehingga prediksi baru dapat digunakan setelah semester 2 selesai.
- Deliverable: notebook, dashboard, pipeline model, prototype Streamlit, dan rekomendasi action items.

### Persiapan

**Sumber data:** [Students' Performance (dicoding_dataset)](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md), berkas `data.csv`: 4.424 mahasiswa, 36 fitur, dan target `Status` (Dropout 32,1%, Enrolled 17,9%, Graduate 49,9%). Tidak ada missing value maupun baris duplikat. Dataset berasal dari Realinho dkk. (2021), UCI Machine Learning Repository.

**Tools:** Python, pandas, NumPy, scikit-learn, joblib, Streamlit, dan Looker Studio.

**Setup environment:**

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Pipeline dilatih dengan scikit-learn 1.9.1; versi ini dikunci di `requirements.txt` dan harus sama saat model dimuat. Gunakan Python 3.11 atau lebih baru (disarankan 3.12).

**Struktur folder:**

```text
submission
├── model
│   ├── dropout_model.joblib
│   └── model_info.json
├── notebook.ipynb
├── app.py
├── README.md
├── requirements.txt
├── data.csv
├── students_dashboard.csv
└── zahwannisa444-dashboard.png
```

## Business Dashboard

Dashboard dibuat dengan Looker Studio menggunakan `students_dashboard.csv` (hasil olahan notebook dengan label yang mudah dibaca dan kolom pengelompokan).

- Link dashboard: [Looker Studio](https://datastudio.google.com/reporting/8e3da884-f892-4746-aecd-ba68237c9aa6)
- Screenshot: [zahwannisa444-dashboard.png](./zahwannisa444-dashboard.png)

Dashboard menampilkan jumlah mahasiswa, jumlah dan persentase dropout, proporsi status, dropout rate per program studi, kelompok usia, status SPP, hutang, beasiswa, jenis kelamin, waktu kuliah, dan jumlah mata kuliah yang lulus di semester 2. Filter tersedia untuk program studi, jenis kelamin, dan waktu kuliah.

## Model Machine Learning

Status `Enrolled` (794 mahasiswa) tidak dipakai dalam pelatihan maupun evaluasi karena hasil akhir studinya belum diketahui. Model dilatih pada 3.630 mahasiswa berstatus Dropout atau Graduate (39,15% Dropout). Pipeline membedakan dua kelas ini. Logistic Regression menjadi baseline yang mudah dijelaskan; Random Forest dan Hist Gradient Boosting menjadi pembanding untuk menangkap pola non-linear. Kandidat dibandingkan dengan 5-fold stratified cross-validation menggunakan average precision (PR-AUC), lalu kandidat dengan skor tertinggi di-*tune* pada data training saja.

Logistic Regression memiliki PR-AUC cross-validation tertinggi dan dipilih setelah tuning (`C=1.0`). Threshold keputusan **0,311534** dipilih dengan memaksimalkan F2 dari prediksi out-of-fold pada data training agar recall Dropout diprioritaskan tanpa menggunakan data uji. Evaluasi akhir memakai data uji berdistribusi asli, tanpa resampling.

| Model | PR-AUC CV (mean) |
|---|---:|
| Logistic Regression (baseline) | 0,9446 |
| Random Forest | 0,9436 |
| Hist Gradient Boosting | 0,9424 |
| Logistic Regression setelah tuning | 0,9446 |

| Evaluasi data uji | Nilai |
|---|---:|
| Jumlah data uji | 726 (442 Graduate, 284 Dropout) |
| Threshold Dropout | 0,311534 |
| Precision (Dropout) | 0,7762 |
| Recall (Dropout) | 0,9648 |
| F1 (Dropout) | 0,8603 |
| ROC-AUC | 0,9757 |
| PR-AUC | 0,9734 |

PR-AUC train dan test masing-masing **0,9521** dan **0,9734**; F1 Dropout train dan test masing-masing **0,8610** dan **0,8603**, sehingga tidak terlihat perbedaan besar yang mengindikasikan overfitting. Pada data uji, confusion matrix menghasilkan 274 true positive, 10 false negative, 79 false positive, dan 363 true negative. Pipeline tersimpan di `model/dropout_model.joblib`, dengan metadata di `model/model_info.json`. Permutation importance tertinggi adalah jumlah mata kuliah lulus semester 2 (0,0869), jumlah lulus semester 1 (0,0707), jumlah mata kuliah diambil semester 2 (0,0324), dan jumlah diambil semester 1 (0,0318). Nilai ini menunjukkan kontribusi prediktif, bukan sebab-akibat.

Recall mengukur bagian mahasiswa Dropout yang ditemukan model; precision mengukur bagian prediksi Dropout yang benar-benar Dropout. False negative berarti mahasiswa yang akhirnya dropout tidak terdeteksi, sedangkan false positive berarti mahasiswa Graduate dapat menerima tindak lanjut yang tidak diperlukan. Model digunakan sebagai alat penyaring/prioritas bimbingan, bukan keputusan otomatis. Status Enrolled diprediksi secara terpisah; hasilnya tidak memiliki metrik benar/salah sebelum status akhir diketahui.

## Menjalankan Sistem Machine Learning

Jalankan prototype secara lokal:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`. Prototype menyediakan prediksi per mahasiswa dan prediksi massal dari CSV. Hasilnya menampilkan probabilitas Dropout, prediksi Dropout/Graduate berdasarkan threshold hasil cross-validation, tingkat risiko, dan faktor yang perlu diperhatikan. Model memerlukan data sampai semester 2 selesai.

**Link prototype (Streamlit Community Cloud):** [Streamlit](https://student-dropout-prediction-zahwa.streamlit.app/)

**Cara deploy ke Streamlit Community Cloud:**
1. Unggah isi folder proyek, termasuk folder `model/` dan `requirements.txt`, ke repository GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io), login dengan GitHub, lalu klik **Create app**.
3. Pilih repository dan branch, isi *Main file path* dengan `app.py`.
4. Di **Advanced settings**, pilih Python 3.12, lalu klik **Deploy**.

## Conclusion

Dari 4.424 mahasiswa, **1.421 (32,1%) berstatus dropout**. Temuan berikut menjawab permasalahan bisnis:

1. **Faktor yang berkaitan dengan dropout:** dropout rate 83,6% pada mahasiswa yang tidak lulus mata kuliah di semester 2; tunggakan SPP 86,6% vs 24,7%; status berhutang 62,0% vs 28,3%; usia 26-30 tahun 59,8% vs 21,0% pada usia <=19. Temuan menunjukkan asosiasi, bukan sebab-akibat.
2. **Kelompok rentan:** Equinculture (55,3%), Informatics Engineering (54,1%), dan Management kelas malam (50,7%) memiliki dropout rate tinggi. Kelompok kecil perlu ditafsirkan hati-hati.
3. **Pemantauan:** dashboard Looker Studio memperlihatkan dropout rate per program studi, demografi, kondisi keuangan, dan performa akademik untuk pemantauan berkala.
4. **Deteksi risiko:** Logistic Regression (C=1.0) pada 726 data uji menghasilkan recall Dropout 0,9648 dan precision 0,7762 pada threshold 0,311534. Model menandai 274 dari 284 siswa Dropout; 79 siswa Graduate juga terindikasi berisiko (false positive). Dari 794 siswa Enrolled yang diprediksi terpisah, 365 berisiko tinggi, 221 sedang, dan 208 rendah. Hasil Enrolled belum dapat dievaluasi karena status akhirnya belum diketahui.

Model menggunakan data sampai semester 2, jadi baru dapat mendukung prioritas pendampingan setelah semester tersebut selesai. Prediksi tidak menggantikan penilaian staf akademik.

### Rekomendasi Action Items

1. **Prioritaskan pendampingan setelah semester 2.** Gunakan skor probabilitas Dropout untuk menyusun antrean tindak lanjut; verifikasi kondisi mahasiswa sebelum intervensi.
2. **Dukung mahasiswa dengan kendala finansial.** Pantau tunggakan SPP dan hutang, tawarkan skema cicilan atau keringanan, serta perluas akses beasiswa.
3. **Sediakan dukungan fleksibel.** Pertimbangkan jadwal, materi daring, dan konseling yang sesuai bagi mahasiswa dewasa dan kelas malam.
4. **Tinjau program studi berisiko.** Evaluasi dukungan akademik dan kurikulum awal pada Equinculture, Informatics Engineering, dan Management kelas malam; hindari menyimpulkan sebab-akibat dari asosiasi.
5. **Pantau hasil intervensi.** Gunakan dashboard untuk memeriksa dropout rate per program studi, kondisi finansial, demografi, dan performa akademik setiap semester.
6. **Evaluasi model berkala.** Setelah status kohort Enrolled diketahui, ukur ulang precision, recall, F1, ROC-AUC, dan PR-AUC; sesuaikan threshold terhadap kapasitas bimbingan.
