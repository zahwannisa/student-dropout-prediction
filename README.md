# Proyek Akhir: Menyelesaikan Permasalahan Jaya Jaya Institut

- Nama: Zahwa Annisa Hendajani
- Email: zahwannisa444@gmail.com
- Id Dicoding: zahwannisa444

## Business Understanding

Jaya Jaya Institut adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan telah meluluskan banyak alumni berreputasi baik. Namun, cukup banyak mahasiswa yang tidak menyelesaikan studinya (dropout). Institusi ingin mendeteksi sedini mungkin mahasiswa yang berpotensi dropout agar dapat diberi bimbingan khusus.

### Permasalahan Bisnis

1. Faktor apa saja yang paling berhubungan dengan dropout?
2. Kelompok mahasiswa dan program studi mana yang paling rentan dropout?
3. Bagaimana institusi dapat memantau performa mahasiswa secara berkelanjutan?
4. Bagaimana institusi dapat mendeteksi mahasiswa berisiko dropout lebih awal?

### Cakupan Proyek

- Analisis data (EDA) untuk mengidentifikasi faktor yang berhubungan dengan dropout.
- Business dashboard untuk memantau dropout dan performa mahasiswa.
- Model machine learning (Random Forest) untuk memprediksi status mahasiswa (Dropout, Enrolled, Graduate).
- Prototype Streamlit untuk prediksi per mahasiswa dan prediksi massal lewat CSV.
- Kesimpulan dan rekomendasi action items.

## Persiapan

**Sumber data:** [Students' Performance (dicoding_dataset)](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md), berkas `data.csv`: 4.424 mahasiswa, 36 fitur, dan target `Status` (Dropout 32,1%, Enrolled 17,9%, Graduate 49,9%). Tidak ada missing value maupun baris duplikat. Dataset asalnya dari Realinho dkk. (2021), UCI Machine Learning Repository.

**Setup environment:**

```
python -m venv venv
# Windows: venv\Scripts\activate | Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Model dilatih dengan scikit-learn 1.9.1, jadi versi ini harus sama saat model dimuat (sudah dikunci di `requirements.txt`). Gunakan Python 3.11 atau lebih baru (disarankan 3.12).

**Struktur folder:**

```
submission
├───model
│   ├───dropout_model.joblib
│   └───model_info.json
├───notebook.ipynb
├───app.py
├───README.md
├───requirements.txt
├───data.csv
├───students_dashboard.csv
└───zahwannisa444_dashboard.png
```

## Business Dashboard

Dashboard dibuat dengan Looker Studio memakai data `students_dashboard.csv` (hasil olahan notebook: label yang mudah dibaca dan kolom pengelompokan).

- Link dashboard: [Looker Studio](https://datastudio.google.com/reporting/8e3da884-f892-4746-aecd-ba68237c9aa6)
- Screenshot: `zahwannisa444_dicoding-dashboard.png`

Dashboard menampilkan jumlah mahasiswa, jumlah dan persentase dropout (KPI), proporsi status mahasiswa, dropout rate per program studi, per kelompok usia, per status SPP, status hutang, beasiswa, jenis kelamin, waktu kuliah, serta per jumlah mata kuliah yang lulus di semester 2. Filter tersedia untuk program studi, jenis kelamin, dan waktu kuliah.

## Menjalankan Sistem Machine Learning

Model terbaik adalah **Random Forest** (hasil tuning dengan GridSearchCV) dalam satu pipeline bersama one-hot encoding, dengan `class_weight='balanced'`. Model memakai 21 fitur: data pendaftaran, kondisi finansial, dan performa semester 1-2.

| Model (5-fold CV, macro F1) | Skor |
|---|---|
| Random Forest | 0,714 (0,717 setelah tuning) |
| Logistic Regression | 0,707 |
| Hist Gradient Boosting | 0,700 |

| Metrik pada data uji (20%) | Nilai |
|---|---|
| Akurasi | 74,7% |
| Macro F1 | 0,703 |
| Dropout: precision / recall | 0,834 / 0,708 |
| Enrolled: precision / recall | 0,437 / 0,591 |
| Graduate: precision / recall | 0,853 / 0,828 |

**Menjalankan prototype secara lokal:**

```
pip install -r requirements.txt
streamlit run app.py
```

Lalu buka `http://localhost:8501`. Prototype punya dua tab:
1. **Prediksi per mahasiswa:** isi formulir (data diri, pendaftaran, keuangan, performa semester 1-2), lalu klik "Prediksi risiko dropout". Hasilnya berupa probabilitas tiap status, tingkat risiko (Rendah < 30%, Sedang 30-60%, Tinggi >= 60% probabilitas dropout), dan faktor yang perlu diperhatikan.
2. **Prediksi massal (CSV):** unggah CSV berformat seperti `data.csv` (misalnya data mahasiswa semester berjalan), lalu unduh hasil prediksi lengkap dengan tingkat risikonya.

**Link prototype (Streamlit Community Cloud):** [Streamlit](https://student-dropout-prediction-zahwa.streamlit.app/)

**Cara deploy ke Streamlit Community Cloud:**
1. Unggah isi folder ini (termasuk folder `model/` dan `requirements.txt`) ke repository GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io), login dengan GitHub, lalu klik **Create app**.
3. Pilih repository dan branch, isi *Main file path* dengan `app.py`.
4. Di **Advanced settings**, pilih Python 3.12, lalu klik **Deploy**.

## Conclusion

Dari 4.424 mahasiswa, **1.421 (32,1%) berstatus dropout**, atau sekitar satu dari tiga mahasiswa. Hasil analisis menjawab permasalahan bisnis sebagai berikut.

**1. Faktor yang paling berhubungan dengan dropout**

| Faktor | Dropout rate tertinggi | Pembanding |
|---|---|---|
| Mata kuliah lulus di semester 2 | 0 lulus: 83,6% | 6 lulus atau lebih: 7,4% |
| SPP | Menunggak: 86,6% | Terkini: 24,7% |
| Hutang | Berhutang: 62,0% | Tidak berhutang: 28,3% |
| Beasiswa | Bukan penerima: 38,7% | Penerima: 12,2% |
| Usia saat mendaftar | 26-30 tahun: 59,8% | 19 tahun ke bawah: 21,0% |
| Jenis kelamin | Laki-laki: 45,1% | Perempuan: 25,1% |
| Waktu kuliah | Malam: 42,9% | Siang: 30,8% |

Nilai masuk (`Admission_grade`) bukan pembeda utama: rata-rata Dropout 125,0 vs Graduate 128,8. Kesulitan lebih banyak muncul setelah perkuliahan berjalan.

**2. Kelompok paling rentan.** Program studi dengan dropout rate tinggi: Equinculture (55,3%), Informatics Engineering (54,1%), dan Management kelas malam (50,7%). Yang terendah: Nursing (15,4%) dan Social Service (18,3%). Program Biofuel Production Technologies tampak tinggi (66,7%) tetapi hanya 12 mahasiswa, sehingga tidak dijadikan dasar kesimpulan.

**3. Pemantauan.** Dashboard memungkinkan institusi memantau dropout rate per program studi, usia, kondisi finansial, dan performa semester secara berkala.

**4. Deteksi dini.** Model Random Forest mendeteksi sekitar 71% mahasiswa yang benar-benar dropout (recall 0,708), dan 83% dari yang diprediksi dropout memang dropout (precision 0,834). Fitur terpenting model adalah performa akademik semester 1-2 (approval rate dan nilai), diikuti program studi, nilai masuk, usia, dan jalur masuk.

**Catatan.** Temuan menunjukkan hubungan (asosiasi), bukan sebab-akibat. Status Enrolled paling sulit diprediksi (F1 0,503). Model memakai data semester 1-2 sehingga paling berguna setelah semester 1 selesai, dan dipakai sebagai alat penyaring awal untuk memprioritaskan bimbingan, bukan keputusan final terhadap individu.

## Rekomendasi Action Items

1. **Sistem peringatan dini setelah semester 1.** Tandai mahasiswa yang lulus sedikit mata kuliah atau bernilai rendah, lalu berikan bimbingan akademik (mentoring sebaya, kelas tambahan) sebelum semester 2 berjalan.
2. **Dukungan finansial proaktif.** Pantau mahasiswa dengan SPP menunggak atau berhutang, tawarkan skema cicilan atau keringanan, dan perluas akses beasiswa karena penerimanya jauh lebih jarang dropout.
3. **Program pendampingan untuk mahasiswa dewasa dan kelas malam.** Sediakan jadwal fleksibel, materi daring, dan konseling bagi mahasiswa berusia di atas 22 tahun dan kelas malam.
4. **Tinjau program studi berisiko tinggi.** Evaluasi beban kuliah, kurikulum semester awal, dan dukungan pada Equinculture, Informatics Engineering, dan Management kelas malam.
5. **Gunakan prototype prediksi secara rutin.** Jalankan prediksi massal tiap akhir semester, prioritaskan mahasiswa berisiko tinggi untuk konseling, dan evaluasi efektivitasnya.
6. **Pantau lewat dashboard.** Tetapkan target penurunan dropout rate (misalnya dari 32% ke di bawah 25%) dan pantau per program studi setiap semester.
