import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from model_config import (
    APPLICATION_MODE_LABELS,
    CATEGORICAL_FEATURES,
    COURSE_LABELS,
    MODEL_FEATURES,
    PREVIOUS_QUALIFICATION_LABELS,
)

MODEL_PATH = "model/dropout_logistic_pipeline.joblib"
THRESHOLD_PATH = "model/dropout_threshold.json"
IMPORTANCE_PATH = "model/model_feature_importance.csv"
DATA_URL = "https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/students_performance/data.csv"


@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    if list(pipeline.feature_names_in_) != MODEL_FEATURES:
        raise ValueError(
            "Fitur pada artefak model tidak sama dengan MODEL_FEATURES. "
            "Jalankan ulang notebook untuk memperbarui model."
        )
    return pipeline


@st.cache_data
def load_reference_data():
    return pd.read_csv(DATA_URL, sep=";")


@st.cache_data
def load_dropout_threshold():
    with open(THRESHOLD_PATH, encoding="utf-8") as file:
        threshold = float(json.load(file)["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError(f"Threshold model di luar rentang [0, 1]: {threshold}")
    return threshold


@st.cache_data
def load_feature_importance():
    importance = pd.read_csv(IMPORTANCE_PATH)
    required_columns = {"feature", "importance_mean", "importance_std"}
    if not required_columns.issubset(importance.columns):
        raise ValueError("File permutation importance memiliki skema kolom yang tidak sesuai.")
    if set(importance["feature"]) != set(MODEL_FEATURES):
        raise ValueError("Permutation importance tidak cocok dengan MODEL_FEATURES.")
    return importance


def format_category(feature, value):
    value = int(value)
    if feature == "Course":
        return f"{value} - {COURSE_LABELS.get(value, 'Unknown course')}"
    if feature == "Application_mode":
        return f"{value} - {APPLICATION_MODE_LABELS.get(value, 'Other admission mode')}"
    if feature == "Application_order":
        return "First choice" if value == 0 else f"Choice {value + 1}"
    if feature == "Previous_qualification":
        return f"{value} - {PREVIOUS_QUALIFICATION_LABELS.get(value, 'Other qualification')}"
    if feature == "Daytime_evening_attendance":
        return "Daytime" if value == 1 else "Evening"
    if feature == "Tuition_fees_up_to_date":
        return "Up to date" if value == 1 else "Not up to date"
    if feature == "Debtor":
        return "Debtor" if value == 1 else "No debt"
    if feature == "Scholarship_holder":
        return "Scholarship holder" if value == 1 else "No scholarship"
    return str(value)


def dropout_rate_summary(data, category_column, label_column):
    summary = (
        data.groupby(category_column, observed=True)
        .agg(
            **{
                "Jumlah mahasiswa": ("Status", "size"),
                "Jumlah dropout": (
                    "Status",
                    lambda statuses: statuses.eq("Dropout").sum(),
                ),
            }
        )
        .reset_index()
        .rename(columns={category_column: label_column})
    )
    summary["Proporsi dropout (%)"] = (
        summary["Jumlah dropout"] / summary["Jumlah mahasiswa"] * 100
    )
    return summary


st.set_page_config(
    page_title="Jaya Jaya Institut - Dropout Risk",
    page_icon=":mortar_board:",
    layout="wide",
)

model = load_model()
reference = load_reference_data()
dropout_threshold = load_dropout_threshold()
feature_importance = load_feature_importance()
classifier = model.named_steps["classifier"]

st.title("Dashboard Risiko Dropout Mahasiswa")
st.caption(
    "Jaya Jaya Institut | Skoring setelah nilai semester 1 tersedia; "
    f"threshold recall-prioritized={dropout_threshold:.3f}; "
    "gunakan hasil sebagai dukungan konsultasi, bukan keputusan otomatis."
)

tab_dashboard, tab_predict, tab_batch = st.tabs(
    ["Dashboard", "Skor Mahasiswa", "Skor Batch"]
)

with tab_dashboard:
    status_labels = {
        "Dropout": "Dropout",
        "Enrolled": "Masih aktif",
        "Graduate": "Lulus",
    }
    dashboard = reference.copy()
    dashboard["Program studi"] = dashboard["Course"].map(COURSE_LABELS).fillna(
        "Program studi lain"
    )
    dashboard["Jadwal kuliah"] = dashboard["Daytime_evening_attendance"].map(
        {0: "Sore", 1: "Siang"}
    )
    dashboard["Kelompok usia"] = pd.cut(
        dashboard["Age_at_enrollment"],
        bins=[0, 19, 24, 29, 39, float("inf")],
        labels=["<20", "20-24", "25-29", "30-39", "40+"],
        include_lowest=True,
    ).astype(str)
    dashboard["Mode pendaftaran"] = dashboard["Application_mode"].map(
        APPLICATION_MODE_LABELS
    ).fillna("Moda lainnya")
    dashboard["Pembayaran biaya kuliah"] = dashboard[
        "Tuition_fees_up_to_date"
    ].map({0: "Belum lunas", 1: "Lunas"})
    dashboard["Status debtor"] = dashboard["Debtor"].map(
        {0: "Tidak ada tunggakan", 1: "Ada tunggakan"}
    )
    dashboard["Status beasiswa"] = dashboard["Scholarship_holder"].map(
        {0: "Bukan penerima", 1: "Penerima beasiswa"}
    )
    dashboard["Status tampilan"] = dashboard["Status"].map(status_labels)

    st.header("Pemantauan Retensi dan Performa Mahasiswa")
    st.caption(
        "Semua proporsi dropout dihitung sebagai jumlah Dropout dibagi seluruh "
        "mahasiswa dalam kategori (termasuk yang masih aktif). Filter berlaku untuk "
        "seluruh chart."
    )
    filter_course, filter_schedule, filter_age = st.columns(3)
    selected_course = filter_course.selectbox(
        "Program studi",
        ["Semua"] + sorted(dashboard["Program studi"].unique().tolist()),
    )
    selected_schedule = filter_schedule.selectbox(
        "Jadwal kuliah", ["Semua", "Siang", "Sore"]
    )
    selected_age = filter_age.selectbox(
        "Usia saat mendaftar",
        ["Semua", "<20", "20-24", "25-29", "30-39", "40+"],
    )

    filtered = dashboard.copy()
    if selected_course != "Semua":
        filtered = filtered.loc[filtered["Program studi"].eq(selected_course)]
    if selected_schedule != "Semua":
        filtered = filtered.loc[filtered["Jadwal kuliah"].eq(selected_schedule)]
    if selected_age != "Semua":
        filtered = filtered.loc[filtered["Kelompok usia"].eq(selected_age)]

    counts = filtered["Status"].value_counts()
    total_students = len(filtered)
    status_columns = st.columns(4)
    status_columns[0].metric("Total mahasiswa", f"{total_students:,}")
    for column, status in zip(status_columns[1:], status_labels):
        count = int(counts.get(status, 0))
        share = count / total_students if total_students else 0
        column.metric(
            status_labels[status],
            f"{count:,}",
            delta=f"{share:.2%} dari hasil filter",
        )

    if filtered.empty:
        st.info("Tidak ada mahasiswa yang cocok dengan filter yang dipilih.")
    else:
        status_summary = (
            filtered["Status"]
            .value_counts()
            .reindex(status_labels, fill_value=0)
            .rename_axis("Status")
            .reset_index(name="Jumlah mahasiswa")
        )
        status_summary["Status"] = status_summary["Status"].map(status_labels)
        status_left, status_right = st.columns(2)
        with status_left:
            fig_status = px.bar(
                status_summary,
                x="Status",
                y="Jumlah mahasiswa",
                color="Status",
                title="Jumlah mahasiswa menurut status",
                labels={"Status": "Status akhir"},
                text="Jumlah mahasiswa",
            )
            st.plotly_chart(fig_status, use_container_width=True)

        with status_right:
            feature_labels = {
                "Application_mode": "Mode pendaftaran",
                "Application_order": "Urutan pilihan program",
                "Course": "Program studi",
                "Previous_qualification": "Kualifikasi sebelumnya",
                "Daytime_evening_attendance": "Jadwal kuliah",
                "Tuition_fees_up_to_date": "Pembayaran biaya kuliah",
                "Debtor": "Status tunggakan",
                "Scholarship_holder": "Status beasiswa",
                "Age_at_enrollment": "Usia saat mendaftar",
                "Previous_qualification_grade": "Nilai kualifikasi sebelumnya",
                "Admission_grade": "Nilai masuk",
                "Curricular_units_1st_sem_credited": "Unit dikreditkan semester 1",
                "Curricular_units_1st_sem_enrolled": "Unit diambil semester 1",
                "Curricular_units_1st_sem_evaluations": "Evaluasi semester 1",
                "Curricular_units_1st_sem_approved": "Unit disetujui semester 1",
                "Curricular_units_1st_sem_grade": "Nilai semester 1",
                "Curricular_units_1st_sem_without_evaluations": "Unit tanpa evaluasi semester 1",
            }
            top_features = (
                feature_importance.nlargest(12, "importance_mean")
                .sort_values("importance_mean")
                .copy()
            )
            top_features["Nama fitur"] = top_features["feature"].map(
                feature_labels
            ).fillna(top_features["feature"])
            fig_importance = px.bar(
                top_features,
                x="importance_mean",
                y="Nama fitur",
                error_x="importance_std",
                orientation="h",
                title="Faktor model teratas (permutation importance)",
                labels={
                    "importance_mean": "Penurunan average precision",
                    "Nama fitur": "Fitur",
                },
            )
            st.plotly_chart(fig_importance, use_container_width=True)

        course_rates = dropout_rate_summary(
            filtered, "Program studi", "Program studi"
        ).sort_values("Proporsi dropout (%)")
        mode_rates = dropout_rate_summary(
            filtered, "Mode pendaftaran", "Mode pendaftaran"
        ).sort_values("Proporsi dropout (%)")
        category_left, category_right = st.columns(2)
        with category_left:
            fig_course = px.bar(
                course_rates,
                x="Proporsi dropout (%)",
                y="Program studi",
                orientation="h",
                title="Proporsi dropout menurut program studi",
                hover_data=["Jumlah mahasiswa", "Jumlah dropout"],
                labels={"Proporsi dropout (%)": "Mahasiswa dropout (%)"},
            )
            fig_course.update_xaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(fig_course, use_container_width=True)
        with category_right:
            fig_mode = px.bar(
                mode_rates,
                x="Proporsi dropout (%)",
                y="Mode pendaftaran",
                orientation="h",
                title="Proporsi dropout menurut mode pendaftaran",
                hover_data=["Jumlah mahasiswa", "Jumlah dropout"],
                labels={"Proporsi dropout (%)": "Mahasiswa dropout (%)"},
            )
            fig_mode.update_xaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(fig_mode, use_container_width=True)

        age_rates = dropout_rate_summary(
            filtered, "Kelompok usia", "Kelompok usia"
        )
        finance_specs = [
            ("Pembayaran biaya kuliah", "Pembayaran biaya kuliah"),
            ("Status debtor", "Status tunggakan"),
            ("Status beasiswa", "Status beasiswa"),
        ]
        finance_columns = st.columns(3)
        for column, (feature, title) in zip(finance_columns, finance_specs):
            rates = dropout_rate_summary(filtered, feature, "Kategori")
            fig_finance = px.bar(
                rates,
                x="Kategori",
                y="Proporsi dropout (%)",
                title=f"Proporsi dropout: {title.lower()}",
                hover_data=["Jumlah mahasiswa", "Jumlah dropout"],
                labels={"Proporsi dropout (%)": "Mahasiswa dropout (%)"},
            )
            fig_finance.update_yaxes(range=[0, 100], ticksuffix="%")
            column.plotly_chart(fig_finance, use_container_width=True)

        fig_age = px.bar(
            age_rates,
            x="Kelompok usia",
            y="Proporsi dropout (%)",
            title="Proporsi dropout menurut usia saat mendaftar",
            hover_data=["Jumlah mahasiswa", "Jumlah dropout"],
            labels={"Proporsi dropout (%)": "Mahasiswa dropout (%)"},
        )
        fig_age.update_yaxes(range=[0, 100], ticksuffix="%")
        st.plotly_chart(fig_age, use_container_width=True)

        approved_units = filtered.melt(
            id_vars="Status tampilan",
            value_vars=[
                "Curricular_units_1st_sem_approved",
                "Curricular_units_2nd_sem_approved",
            ],
            var_name="Semester",
            value_name="Unit disetujui",
        )
        approved_units["Semester"] = approved_units["Semester"].map(
            {
                "Curricular_units_1st_sem_approved": "Semester 1",
                "Curricular_units_2nd_sem_approved": "Semester 2",
            }
        )
        grades = filtered.melt(
            id_vars="Status tampilan",
            value_vars=[
                "Curricular_units_1st_sem_grade",
                "Curricular_units_2nd_sem_grade",
            ],
            var_name="Semester",
            value_name="Nilai rata-rata",
        )
        grades["Semester"] = grades["Semester"].map(
            {
                "Curricular_units_1st_sem_grade": "Semester 1",
                "Curricular_units_2nd_sem_grade": "Semester 2",
            }
        )
        performance_left, performance_right = st.columns(2)
        with performance_left:
            fig_approved_units = px.box(
                approved_units,
                x="Status tampilan",
                y="Unit disetujui",
                color="Semester",
                points=False,
                title="Unit disetujui menurut status dan semester",
                labels={"Status tampilan": "Status akhir"},
            )
            st.plotly_chart(fig_approved_units, use_container_width=True)
        with performance_right:
            fig_grades = px.box(
                grades,
                x="Status tampilan",
                y="Nilai rata-rata",
                color="Semester",
                points=False,
                title="Nilai akademik menurut status dan semester",
                labels={"Status tampilan": "Status akhir"},
            )
            st.plotly_chart(fig_grades, use_container_width=True)
        st.caption(
            "Boxplot memakai hasil historis yang tersedia. Semester 2 memberi konteks "
            "retensi setelah tahun pertama, tetapi tidak digunakan oleh model prediksi dini."
        )

with tab_predict:
    st.subheader("Skor risiko satu mahasiswa")
    st.caption(
        "Masukkan data penerimaan dan hasil semester 1. Fitur semester 2 tidak "
        "diminta karena belum tersedia pada titik penggunaan model."
    )

    enrollment_features = [
        feature for feature in MODEL_FEATURES if "_1st_sem_" not in feature
    ]
    semester_one_features = [
        feature for feature in MODEL_FEATURES if "_1st_sem_" in feature
    ]
    if sorted(enrollment_features + semester_one_features) != sorted(MODEL_FEATURES):
        raise ValueError("Pengelompokan form tidak cocok dengan MODEL_FEATURES.")

    input_values = {}
    with st.form("student_risk_form"):
        st.markdown("#### Penerimaan dan informasi awal")
        columns = st.columns(3)
        for index, feature in enumerate(enrollment_features):
            column = columns[index % len(columns)]
            if feature in CATEGORICAL_FEATURES:
                options = sorted(
                    int(value) for value in reference[feature].dropna().unique()
                )
                input_values[feature] = column.selectbox(
                    feature.replace("_", " "),
                    options,
                    format_func=lambda value, name=feature: format_category(name, value),
                    key=f"input_{feature}",
                )
            else:
                median = float(reference[feature].median())
                if pd.api.types.is_integer_dtype(reference[feature]):
                    input_values[feature] = column.number_input(
                        feature.replace("_", " "),
                        value=int(round(median)),
                        step=1,
                        key=f"input_{feature}",
                    )
                else:
                    input_values[feature] = column.number_input(
                        feature.replace("_", " "),
                        value=median,
                        step=0.1,
                        key=f"input_{feature}",
                    )

        st.markdown("#### Performa semester 1")
        columns = st.columns(3)
        for index, feature in enumerate(semester_one_features):
            column = columns[index % len(columns)]
            median = float(reference[feature].median())
            if pd.api.types.is_integer_dtype(reference[feature]):
                input_values[feature] = column.number_input(
                    feature.replace("_", " "),
                    value=int(round(median)),
                    step=1,
                    key=f"input_{feature}",
                )
            else:
                input_values[feature] = column.number_input(
                    feature.replace("_", " "),
                    value=median,
                    step=0.1,
                    key=f"input_{feature}",
                )

        submitted = st.form_submit_button("Hitung skor risiko dropout", type="primary")

    if submitted:
        row = pd.DataFrame(
            [[input_values[feature] for feature in MODEL_FEATURES]],
            columns=MODEL_FEATURES,
        )
        dropout_class_index = list(classifier.classes_).index(1)
        dropout_score = float(model.predict_proba(row)[0, dropout_class_index])
        predicted_dropout = dropout_score >= dropout_threshold

        st.metric("Probabilitas dropout", f"{dropout_score:.1%}")
        st.caption(f"Threshold tindak lanjut: {dropout_threshold:.3f}")
        if predicted_dropout:
            st.error("Model menandai mahasiswa ini untuk tindak lanjut.")
            st.info(
                "Tawarkan konsultasi dosen wali dan dukungan akademik/finansial; "
                "verifikasi kebutuhan mahasiswa sebelum bertindak."
            )
        else:
            st.success("Skor berada di bawah threshold tindak lanjut yang dipilih.")

with tab_batch:
    st.subheader("Skor risiko beberapa mahasiswa")
    st.caption(
        f"CSV wajib berisi semua {len(MODEL_FEATURES)} kolom MODEL_FEATURES. "
        "Kolom Status opsional dan tidak digunakan saat prediksi."
    )
    uploaded = st.file_uploader("Pilih CSV", type=["csv"])

    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [feature for feature in MODEL_FEATURES if feature not in batch.columns]
        if missing:
            st.error("Kolom MODEL_FEATURES yang belum tersedia: " + ", ".join(missing))
        else:
            batch_features = batch[MODEL_FEATURES].copy()
            for feature in MODEL_FEATURES:
                batch_features[feature] = pd.to_numeric(
                    batch_features[feature], errors="coerce"
                )

            invalid = [
                feature
                for feature in MODEL_FEATURES
                if batch_features[feature].isna().any()
            ]
            if invalid:
                st.error(
                    "Kolom fitur berisi nilai kosong atau non-numerik: "
                    + ", ".join(invalid)
                )
            else:
                probabilities = model.predict_proba(batch_features)
                dropout_class_index = list(classifier.classes_).index(1)
                dropout_scores = probabilities[:, dropout_class_index]
                output = batch.copy()
                output["Predicted_Status"] = pd.Series(
                    (dropout_scores >= dropout_threshold).astype(int),
                    index=output.index,
                ).map(
                    {0: "Graduate", 1: "Dropout"}
                )
                output["Dropout_Risk_Score"] = dropout_scores
                st.success(f"Berhasil memberi skor pada {len(output)} baris.")
                st.dataframe(output, use_container_width=True)
                st.download_button(
                    "Unduh hasil skoring",
                    data=output.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_skor_risiko_dropout.csv",
                    mime="text/csv",
                )
