import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


MODEL_PATH = "model/model_rf.pkl"
ENCODER_PATH = "model/label_encoder.pkl"
DATA_URL = "https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/students_performance/data.csv"


@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, encoder
    except Exception:
        # Fallback: latih ulang otomatis jika .pkl tidak cocok dengan versi Python/sklearn server
        df = pd.read_csv(DATA_URL, sep=";")
        X = df.drop(columns=["Status"])
        y = df["Status"]
        encoder = LabelEncoder()
        y_encoded = encoder.fit_transform(y)
        model = RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        )
        model.fit(X, y_encoded)
        return model, encoder


model, encoder = load_artifacts()
reference = load_reference_data()
feature_names = list(model.feature_names_in_)


@st.cache_data
def load_reference_data():
    return pd.read_csv(DATA_URL, sep=";")


model, encoder = load_artifacts()
reference = load_reference_data()
feature_names = list(model.feature_names_in_)

st.set_page_config(
    page_title="Jaya Jaya Institut - Prediksi Status Mahasiswa",
    page_icon=":mortar_board:",
    layout="wide",
)

st.title("Dashboard Prediksi Status Mahasiswa")
st.caption("Jaya Jaya Institut | Deteksi risiko dropout dan status kelulusan")

tab_dashboard, tab_predict, tab_batch = st.tabs(
    ["Dashboard", "Prediksi Mahasiswa", "Prediksi Batch"]
)

with tab_dashboard:
    col1, col2, col3 = st.columns(3)
    status_counts = reference["Status"].value_counts()
    col1.metric("Jumlah Mahasiswa", f"{len(reference):,}")
    col2.metric("Persentase Dropout", f"{status_counts.get('Dropout', 0) / len(reference):.1%}")
    col3.metric("Jumlah Fitur", len(feature_names))

    left, right = st.columns(2)
    with left:
        fig_status = px.bar(
            status_counts.rename_axis("Status").reset_index(name="Jumlah"),
            x="Status",
            y="Jumlah",
            color="Status",
            title="Distribusi Status Mahasiswa",
        )
        st.plotly_chart(fig_status, use_container_width=True)

    with right:
        importances = pd.Series(model.feature_importances_, index=feature_names)
        top_features = importances.sort_values(ascending=False).head(12).sort_values()
        fig_importance = px.bar(
            top_features,
            orientation="h",
            title="12 Fitur Paling Penting",
            labels={"value": "Importance", "index": "Fitur"},
        )
        st.plotly_chart(fig_importance, use_container_width=True)

    st.subheader("Ringkasan Akademik")
    academic_columns = [
        "Curricular_units_1st_sem_grade",
        "Curricular_units_1st_sem_approved",
        "Curricular_units_2nd_sem_grade",
        "Curricular_units_2nd_sem_approved",
    ]
    st.dataframe(reference[academic_columns].describe().T, use_container_width=True)

with tab_predict:
    st.subheader("Masukkan Profil Mahasiswa")

    if "profile" not in st.session_state:
        st.session_state.profile = {
            name: float(reference[name].median())
            for name in feature_names
        }

    profile_tabs = st.tabs(["Profil Utama", "Semester 1", "Semester 2", "Sosial Ekonomi"])
    input_values = {}

    primary_names = [
        "Marital_status", "Application_mode", "Application_order", "Course",
        "Daytime_evening_attendance", "Previous_qualification",
        "Previous_qualification_grade", "Age_at_enrollment", "Gender",
        "Admission_grade", "Scholarship_holder", "Tuition_fees_up_to_date",
        "Debtor", "Displaced", "International",
    ]
    with profile_tabs[0]:
        cols = st.columns(3)
        for index, name in enumerate(primary_names):
            default = float(reference[name].median())
            input_values[name] = cols[index % 3].number_input(
                name, value=default, step=1.0, key=f"predict_{name}"
            )

    semester_one = [name for name in feature_names if "_1st_sem_" in name]
    with profile_tabs[1]:
        cols = st.columns(3)
        for index, name in enumerate(semester_one):
            default = float(reference[name].median())
            input_values[name] = cols[index % 3].number_input(
                name, value=default, step=1.0, key=f"predict_{name}"
            )

    semester_two = [name for name in feature_names if "_2nd_sem_" in name]
    with profile_tabs[2]:
        cols = st.columns(3)
        for index, name in enumerate(semester_two):
            default = float(reference[name].median())
            input_values[name] = cols[index % 3].number_input(
                name, value=default, step=1.0, key=f"predict_{name}"
            )

    with profile_tabs[3]:
        used = set(primary_names + semester_one + semester_two)
        remaining = [name for name in feature_names if name not in used]
        cols = st.columns(3)
        for index, name in enumerate(remaining):
            default = float(reference[name].median())
            input_values[name] = cols[index % 3].number_input(
                name, value=default, step=1.0, key=f"predict_{name}"
            )

    if st.button("Prediksi Status", type="primary"):
        row = pd.DataFrame([[input_values[name] for name in feature_names]], columns=feature_names)
        prediction = model.predict(row)[0]
        probability = model.predict_proba(row)[0]
        result = encoder.inverse_transform([prediction])[0]
        confidence = probability.max()

        if result == "Dropout":
            st.error(f"Prediksi: **{result}** (keyakinan {confidence:.1%})")
            st.info("Disarankan untuk tindak lanjut oleh dosen wali atau unit bimbingan akademik.")
        elif result == "Graduate":
            st.success(f"Prediksi: **{result}** (keyakinan {confidence:.1%})")
        else:
            st.warning(f"Prediksi: **{result}** (keyakinan {confidence:.1%})")

        probability_table = pd.DataFrame({
            "Status": encoder.classes_,
            "Probabilitas": probability,
        }).sort_values("Probabilitas", ascending=False)
        st.bar_chart(probability_table.set_index("Status"))

with tab_batch:
    st.subheader("Prediksi Banyak Mahasiswa")
    st.caption(
        "Unggah CSV yang memiliki kolom fitur model. Kolom Status dapat disertakan "
        "dan tidak akan digunakan sebagai fitur."
    )
    uploaded = st.file_uploader("Pilih berkas CSV", type=["csv"])

    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [name for name in feature_names if name not in batch.columns]
        if missing:
            st.error("Kolom yang belum tersedia: " + ", ".join(missing))
        else:
            batch_features = batch[feature_names]
            predictions = model.predict(batch_features)
            probabilities = model.predict_proba(batch_features)
            output = batch.copy()
            output["Predicted_Status"] = encoder.inverse_transform(predictions)
            output["Confidence"] = probabilities.max(axis=1)
            st.success(f"Berhasil memprediksi {len(output)} baris.")
            st.dataframe(output, use_container_width=True)
            csv_output = output.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh hasil prediksi",
                data=csv_output,
                file_name="hasil_prediksi_mahasiswa.csv",
                mime="text/csv",
            )
