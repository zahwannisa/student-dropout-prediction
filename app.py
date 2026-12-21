import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
INFO_PATH = BASE_DIR / "model" / "model_info.json"

COURSE_LABELS = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (evening attendance)", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education",
    9991: "Management (evening attendance)",
}
MARITAL_LABELS = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced", 5: "Facto union", 6: "Legally separated"}
APP_MODE_LABELS = {
    1: "1st phase - general contingent", 2: "Ordinance No. 612/93",
    5: "1st phase - special contingent (Azores Island)", 7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99", 15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira Island)", 17: "2nd phase - general contingent",
    18: "3rd phase - general contingent", 26: "Ordinance No. 533-A/99, item b2) (Different Plan)",
    27: "Ordinance No. 533-A/99, item b3 (Other Institution)", 39: "Over 23 years old",
    42: "Transfer", 43: "Change of course", 44: "Technological specialization diploma holders",
    51: "Change of institution/course", 53: "Short cycle diploma holders",
    57: "Change of institution/course (International)",
}
CLASS_LABELS = {0: "Lulus (Graduate)", 1: "Dropout"}
RISK_LOW, RISK_HIGH = 0.30, 0.60  # batas probabilitas Dropout


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    if INFO_PATH.exists():
        return json.loads(INFO_PATH.read_text())
    return {}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan fitur approval rate (sama seperti saat training)."""
    df = df.copy()
    for s in ["1st", "2nd"]:
        enrolled = df[f"Curricular_units_{s}_sem_enrolled"].replace(0, np.nan)
        df[f"Approval_rate_{s}"] = (df[f"Curricular_units_{s}_sem_approved"] / enrolled).fillna(0)
    return df


def risk_level(p_dropout: float) -> str:
    if p_dropout >= RISK_HIGH:
        return "Tinggi"
    if p_dropout >= RISK_LOW:
        return "Sedang"
    return "Rendah"


def predict_dropout_proba(model, df: pd.DataFrame) -> pd.Series:
    features = list(model.named_steps["preprocessor"].feature_names_in_)
    dropout_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(add_features(df)[features])[:, dropout_index]
    return pd.Series(probabilities, index=df.index, name="Probabilitas_Dropout")


def attention_points(row: dict) -> list:
    points = []
    if row["Tuition_fees_up_to_date"] == 0:
        points.append("SPP menunggak")
    if row["Debtor"] == 1:
        points.append("Status berhutang")
    if row["Scholarship_holder"] == 0 and (row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1):
        points.append("Belum menerima beasiswa padahal ada kendala keuangan")
    for s, label in [("1st", "semester 1"), ("2nd", "semester 2")]:
        enrolled = row[f"Curricular_units_{s}_sem_enrolled"]
        approved = row[f"Curricular_units_{s}_sem_approved"]
        if enrolled > 0 and approved / enrolled < 0.5:
            points.append(f"Kurang dari separuh mata kuliah lulus di {label}")
        grade = row[f"Curricular_units_{s}_sem_grade"]
        if enrolled > 0 and grade < 10:
            points.append(f"Nilai rata-rata {label} di bawah 10")
    if row["Age_at_enrollment"] >= 25:
        points.append("Mendaftar pada usia 25 tahun ke atas")
    if row["Daytime_evening_attendance"] == 0:
        points.append("Kelas malam")
    return points


def show_result(p_drop: float, row: dict, threshold: float):
    level = risk_level(p_drop)
    pred = 1 if p_drop >= threshold else 0
    icon = {"Rendah": "🟢", "Sedang": "🟠", "Tinggi": "🔴"}[level]

    c1, c2, c3 = st.columns(3)
    c1.metric("Prediksi status", CLASS_LABELS[pred])
    c2.metric("Probabilitas dropout", f"{p_drop:.1%}")
    c3.metric("Tingkat risiko dropout", f"{icon} {level}")

    st.markdown("**Probabilitas status**")
    st.write(f"{CLASS_LABELS[1]}: {p_drop:.1%}")
    st.progress(p_drop)
    st.write(f"{CLASS_LABELS[0]}: {1 - p_drop:.1%}")
    st.progress(1 - p_drop)

    points = attention_points(row)
    if points:
        st.markdown("**Faktor yang perlu diperhatikan**")
        for p in points:
            st.write(f"- {p}")
    if level == "Tinggi":
        st.error("Risiko dropout tinggi: disarankan konseling akademik dan finansial sesegera mungkin.")
    elif level == "Sedang":
        st.warning("Risiko dropout sedang: pantau perkembangan dan tawarkan pendampingan.")
    else:
        st.success("Risiko dropout rendah: lanjutkan pemantauan rutin.")


def single_form(model, threshold: float):
    st.subheader("Data mahasiswa")
    with st.form("form_mahasiswa"):
        st.markdown("##### Data diri")
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Jenis kelamin", [0, 1], format_func={0: "Perempuan", 1: "Laki-laki"}.get)
        age = c2.number_input("Usia saat mendaftar", min_value=16, max_value=70, value=19)
        marital = c3.selectbox("Status pernikahan", list(MARITAL_LABELS), format_func=MARITAL_LABELS.get)

        st.markdown("##### Pendaftaran")
        c1, c2 = st.columns(2)
        course = c1.selectbox("Program studi", list(COURSE_LABELS), index=list(COURSE_LABELS).index(9500),
                              format_func=COURSE_LABELS.get)
        app_mode = c2.selectbox("Jalur masuk", list(APP_MODE_LABELS), format_func=APP_MODE_LABELS.get)
        c1, c2, c3, c4 = st.columns(4)
        attendance = c1.selectbox("Waktu kuliah", [1, 0], format_func={1: "Siang", 0: "Malam"}.get)
        app_order = c2.number_input("Urutan pilihan prodi (0 = pilihan pertama)", 0, 9, 1)
        prev_grade = c3.number_input("Nilai kualifikasi sebelumnya (0-200)", 0.0, 200.0, 130.0)
        adm_grade = c4.number_input("Nilai masuk (0-200)", 0.0, 200.0, 125.0)

        st.markdown("##### Keuangan dan latar belakang")
        c1, c2, c3, c4 = st.columns(4)
        fees = c1.selectbox("SPP terkini?", [1, 0], format_func={1: "Ya, terkini", 0: "Menunggak"}.get)
        debtor = c2.selectbox("Berhutang?", [0, 1], format_func={0: "Tidak", 1: "Ya"}.get)
        scholarship = c3.selectbox("Penerima beasiswa?", [0, 1], format_func={0: "Tidak", 1: "Ya"}.get)
        displaced = c4.selectbox("Perantau (displaced)?", [0, 1], format_func={0: "Tidak", 1: "Ya"}.get)

        st.markdown("##### Performa akademik")
        c1, c2, c3 = st.columns(3)
        enr1 = c1.number_input("Semester 1: mata kuliah diambil", 0, 30, 6)
        app1 = c2.number_input("Semester 1: mata kuliah lulus", 0, 30, 5)
        gr1 = c3.number_input("Semester 1: nilai rata-rata (0-20)", 0.0, 20.0, 12.0)
        c1, c2, c3 = st.columns(3)
        enr2 = c1.number_input("Semester 2: mata kuliah diambil", 0, 30, 6)
        app2 = c2.number_input("Semester 2: mata kuliah lulus", 0, 30, 5)
        gr2 = c3.number_input("Semester 2: nilai rata-rata (0-20)", 0.0, 20.0, 12.0)

        submitted = st.form_submit_button("Prediksi risiko dropout", type="primary")

    if submitted:
        if app1 > enr1 or app2 > enr2:
            st.error("Jumlah mata kuliah lulus tidak boleh melebihi jumlah mata kuliah yang diambil.")
            return
        row = {
            "Course": course, "Application_mode": app_mode, "Marital_status": marital, "Gender": gender,
            "Age_at_enrollment": age, "Daytime_evening_attendance": attendance, "Debtor": debtor,
            "Tuition_fees_up_to_date": fees, "Scholarship_holder": scholarship, "Displaced": displaced,
            "Previous_qualification_grade": prev_grade, "Admission_grade": adm_grade,
            "Application_order": app_order,
            "Curricular_units_1st_sem_enrolled": enr1, "Curricular_units_1st_sem_approved": app1,
            "Curricular_units_1st_sem_grade": gr1,
            "Curricular_units_2nd_sem_enrolled": enr2, "Curricular_units_2nd_sem_approved": app2,
            "Curricular_units_2nd_sem_grade": gr2,
        }
        p_dropout = float(predict_dropout_proba(model, pd.DataFrame([row])).iloc[0])
        st.divider()
        st.subheader("Hasil prediksi")
        show_result(p_dropout, row, threshold)


def batch_tab(model, threshold: float):
    st.subheader("Prediksi massal dari file CSV")
    st.write("Unggah CSV dengan kolom seperti dataset Students' Performance "
             "(pemisah `;` atau `,`). Kolom `Status` boleh tidak ada.")
    required = [c for c in model.named_steps["preprocessor"].feature_names_in_
                if not c.startswith("Approval_rate_")]
    required += [f"Curricular_units_{s}_sem_enrolled" for s in ["1st", "2nd"]]
    required = list(dict.fromkeys(required))
    with st.expander("Kolom yang wajib ada"):
        st.code(", ".join(required))

    file = st.file_uploader("Pilih file CSV", type=["csv"])
    if file is None:
        return
    try:
        df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        st.error(f"File tidak dapat dibaca: {exc}")
        return
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error("Kolom berikut tidak ditemukan: " + ", ".join(missing))
        return

    p_dropout = predict_dropout_proba(model, df)
    out = pd.DataFrame(index=df.index)
    out["Probabilitas_Dropout"] = p_dropout.round(4)
    out["Prediksi"] = np.where(p_dropout >= threshold, "Dropout", "Graduate")
    out["Tingkat_Risiko"] = out["Probabilitas_Dropout"].map(risk_level)
    result = pd.concat([df, out], axis=1)

    st.success(f"{len(result):,} mahasiswa berhasil diprediksi.")
    counts = out["Tingkat_Risiko"].value_counts().reindex(["Tinggi", "Sedang", "Rendah"]).fillna(0).astype(int)
    c1, c2, c3 = st.columns(3)
    c1.metric("Risiko tinggi", int(counts["Tinggi"]))
    c2.metric("Risiko sedang", int(counts["Sedang"]))
    c3.metric("Risiko rendah", int(counts["Rendah"]))
    st.bar_chart(counts)

    st.markdown("**20 mahasiswa dengan risiko dropout tertinggi**")
    st.dataframe(result.sort_values("Probabilitas_Dropout", ascending=False).head(20))
    st.download_button("Unduh hasil prediksi (CSV)", result.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_prediksi_dropout.csv", mime="text/csv")


def main():
    st.set_page_config(page_title="Prediksi Dropout - Jaya Jaya Institut", page_icon="🎓", layout="wide")
    st.title("🎓 Prediksi Risiko Dropout Mahasiswa")
    st.caption("Jaya Jaya Institut - alat bantu deteksi dini untuk bimbingan akademik")

    if not MODEL_PATH.exists():
        st.error("Berkas model tidak ditemukan di model/dropout_model.joblib.")
        st.stop()
    model = load_model()
    info = load_info()
    if "decision_threshold" not in info:
        st.error("Metadata model tidak memiliki decision_threshold. Jalankan ulang notebook untuk memperbaruinya.")
        st.stop()
    threshold = float(info["decision_threshold"])

    with st.sidebar:
        st.header("Tentang model")
        st.write(f"{info['selected_model']} memprediksi Dropout dibanding Graduate. Status Enrolled dikeluarkan dari pelatihan.")
        st.write(f"Threshold keputusan Dropout: **{threshold:.2f}** (dipilih dari prediksi cross-validation data latih).")
        st.write(f"Recall Dropout: **{info['dropout_recall']:.1%}**")
        st.write(f"Precision Dropout: **{info['dropout_precision']:.1%}**")
        st.write(f"PR-AUC: **{info['test_average_precision']:.3f}**")
        st.markdown(f"**Tingkat risiko** (probabilitas dropout): Rendah < {RISK_LOW:.0%}, "
                    f"Sedang {RISK_LOW:.0%}-{RISK_HIGH:.0%}, Tinggi >= {RISK_HIGH:.0%}")
        st.info("Hasil prediksi adalah alat penyaring awal untuk memprioritaskan bimbingan, "
                "bukan keputusan final terhadap individu. Fitur mencakup nilai semester 1 dan 2, "
                "jadi prediksi dilakukan setelah semester 2 selesai.")

    tab1, tab2 = st.tabs(["Prediksi per mahasiswa", "Prediksi massal (CSV)"])
    with tab1:
        single_form(model, threshold)
    with tab2:
        batch_tab(model, threshold)


if __name__ == "__main__":
    main()
