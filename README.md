# Proyek Akhir: Menyelesaikan Permasalahan Jaya Jaya Institut

## Business Understanding

Jaya Jaya Institut ingin memahami pola performa mahasiswa dan menurunkan angka mahasiswa yang berhenti studi (_dropout_). Proyek ini menyiapkan ringkasan hasil dan indikator akademik untuk membantu tim institusi memprioritaskan tindak lanjut.

### Permasalahan Bisnis

- Institusi membutuhkan pemantauan distribusi status dan performa akademik mahasiswa per kelompok.
- Diperlukan identifikasi faktor yang berkaitan dengan risiko dropout agar bantuan dapat diprioritaskan.
- Hasil analisis perlu dibedakan dari prediksi risiko dini agar tidak memicu intervensi berdasarkan informasi yang belum tersedia.

### Cakupan Proyek

- Memuat dan memvalidasi data performa mahasiswa.
- Melakukan pemrosesan data, analisis eksploratif, dan pemodelan klasifikasi.
- Melatih Random Forest baseline dan mengevaluasi metrik klasifikasi per kelas.
- Menyimpan model serta menyediakannya melalui aplikasi Streamlit.
- Memberikan kesimpulan dan rekomendasi tindakan bagi pihak institusi.

### Persiapan

**Sumber data:** dataset Dicoding [Students' Academic Performance](https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/students_performance/data.csv), merujuk pada [UCI Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).

Dataset berisi 4.424 baris dan 37 kolom. Kolom `Status` digunakan sebagai target dan memiliki kelas `Dropout`, `Enrolled`, serta `Graduate`. Dataset UCI dirilis dengan lisensi CC BY 4.0; cantumkan atribusi UCI saat mendistribusikan ulang data.

**Setup environment:**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Business Dashboard

Dashboard analitik bisnis dibangun menggunakan **Looker Studio** dengan judul **Analisis Prediksi Status Kelulusan Mahasiswa (Jaya Jaya Institut)** untuk memantau distribusi status mahasiswa, mengidentifikasi program studi dengan tingkat _dropout_ tinggi, serta menganalisis keterkaitan faktor finansial (beasiswa dan risiko tunggakan) terhadap keberhasilan studi.

> **Akses Dashboard:** _(https://datastudio.google.com/reporting/ca0f030b-4c85-4bbb-a6df-882ab20dd503)_

1. Filter Interaktif (Global Controls)
   Dashboard dilengkapi 4 filter _drop-down_ di bagian kiri atas agar manajemen dapat menyaring seluruh visualisasi secara dinamis:

- `course_name`: Filter berdasarkan program studi.
- `age_group`: Filter berdasarkan kelompok usia saat mendaftar.
- `status`: Filter berdasarkan status akhir mahasiswa (`Graduate`, `Dropout`, `Enrolled`).
- `attendance_schedule`: Filter berdasarkan jadwal kuliah (`Daytime` / `Evening`).

2.  Ringkasan KPI (Scorecards)
    Lima kartu metrik utama menampilkan gambaran besar performa 4.424 mahasiswa:
    | Metrik | Nilai | Keterangan |
    | :--- | :--- | :--- |
    | **Total Mahasiswa** | **4.424** | Total seluruh data mahasiswa (`SUM(student_count)`). |
    | **Dropout Rate** | **32,12%** | Persentase mahasiswa yang berhenti studi. |
    | **Graduation Rate** | **49,93%** | Persentase mahasiswa yang berhasil lulus. |
    | **Enrolled Share (`enrolled_flag`)** | **17,95%** | Persentase mahasiswa yang masih berstatus aktif. |
    | **Avg Admission Grade (`admission_grade`)** | **126,98** | Rata-rata nilai masuk mahasiswa (skala 0–200). |

3.  Rincian Visualisasi & Insight Utama

4.  **Distribusi Status Mahasiswa (_Donut Chart_: `status menurut total mahasiswa`)**
    - Menampilkan proporsi keseluruhan status akhir mahasiswa secara visual: **Graduate** sebesar ~49,9% (biru), **Dropout** sebesar ~32,1% (oranye), dan **Enrolled** sebesar ~17,9% (ungu).
    - _Insight:_ Hampir sepertiga dari total mahasiswa mengalami _dropout_, sehingga menjadi prioritas utama evaluasi institusi.

5.  **Dropout Rate menurut Program Studi (_Horizontal Bar Chart_: `Dropout Rate menurut Prodi`)**
    - Mengurutkan tingkat _dropout_ tertinggi hingga terendah per program studi:
      - **Biofuel Production Technologies:** 0,67 (67%)
      - **Equinculture:** 0,55 (55%)
      - **Informatics Engineering:** 0,54 (54%)
      - **Management (evening attendance):** 0,51 (51%)
      - **Basic Education:** 0,44 (44%)
      - **Agronomy:** 0,41 (41%)
      - **Oral Hygiene, Animation and Multimedia Design, & Tourism:** masing-masing 0,38 (38%)
    - _Insight:_ Empat program studi teratas memiliki tingkat _dropout_ di atas 50%, sehingga membutuhkan peninjauan akademik dan pendampingan khusus.

6.  **Distribusi Status berdasarkan Risiko Finansial (_100% Stacked Bar Chart_: `Record Count menurut Risk Segment dan status`)**
    - Membandingkan komposisi status mahasiswa ke dalam 3 segmen risiko finansial:
      - **Standard**
      - **Scholarship Supported** (penerima beasiswa)
      - **High Financial Risk** (memiliki tunggakan biaya kuliah / status _debtor_)
    - _Insight:_ Segmen **High Financial Risk** menunjukkan porsi **Dropout** yang sangat dominan dibandingkan **Graduate**. Sebaliknya, segmen **Scholarship Supported** didominasi oleh mahasiswa berstatus **Graduate**.

7.  **Perbandingan Status berdasarkan Beasiswa (_Grouped Bar Chart_: `student_count menurut scholarship_status dan status`)**
    - **Penerima Beasiswa (`Yes`):** 835 `Graduate`, 134 `Dropout`, dan 130 `Enrolled`.
    - **Non-Beasiswa (`No`):** 1.374 `Graduate`, 1.287 `Dropout`, dan 664 `Enrolled`.
    - _Insight:_ Mahasiswa penerima beasiswa memiliki rasio kelulusan yang jauh lebih tinggi dibandingkan mahasiswa tanpa beasiswa.

8.  **Tabel Eksekutif Detail (_Table with Heatmap_)**
    - Menyajikan ringkasan angka detail per program studi yang diurutkan dari `Dropout Rate` tertinggi, dilengkapi pewarnaan _heatmap_ untuk kolom `Record Count`, `Dropout Rate`, dan `Graduation Rate`.
    - _Insight:_ Selain melihat persentase risiko, tabel ini membantu memprioritaskan dampak berdasarkan jumlah mahasiswa. Misalnya, meskipun _Biofuel Production Technologies_ memiliki `Dropout Rate` tertinggi (0,67), jumlah mahasiswanya hanya 12 orang—sedangkan _Management (evening attendance)_ (268 mahasiswa, _dropout_ 0,51) dan _Informatics Engineering_ (170 mahasiswa, _dropout_ 0,54) menyumbang jumlah mahasiswa _dropout_ yang jauh lebih besar.

## Conclusion

Pada test set stratified 20% (885 mahasiswa), Random Forest mencapai akurasi 77,74%. Recall `Dropout` adalah 0,76, sedangkan recall `Enrolled` hanya 0,35; karena itu model belum cukup kuat untuk mengandalkan prediksi semua kelas secara setara. Interpretasikan precision/recall per kelas dan confusion matrix, bukan akurasi saja.

Model saat ini menggunakan nilai sampai semester 2, sehingga cocok untuk klasifikasi retrospektif setelah data tersebut tersedia, bukan deteksi dini saat pendaftaran. Model harus menjadi pendukung keputusan, bukan penentu tunggal pemberian bantuan.

### Rekomendasi Action Items

- Prioritaskan bimbingan akademik bagi mahasiswa dengan prediksi `Dropout` atau nilai semester yang rendah.
- Monitor jumlah mata kuliah yang disetujui, nilai semester, dan status evaluasi secara berkala.
- Hubungi mahasiswa dengan tunggakan pembayaran atau status kebutuhan khusus untuk menawarkan dukungan secara proporsional.
- Gunakan daftar prediksi berisiko sebagai pemicu sesi konsultasi, lalu verifikasi dengan kondisi aktual mahasiswa.
- Evaluasi model setiap semester menggunakan data baru untuk mencegah penurunan performa akibat perubahan populasi.
