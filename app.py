import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

def get_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()
    
# CONFIG
st.set_page_config(
    page_title="Sistem Prediksi",
    layout="wide",
)
st.markdown(
    """
<div>
  <div class="card-title1"> Prediksi Kelanjutan Pendidikan Siswa</div>
  <div class="card-sub1">
    Aplikasi <i>decision support</i> untuk memprediksi apakah siswa akan melanjutkan ke <b>MA Assa'idiyyah</b>
    berdasarkan data siswa dan kuesioner.
  </div>
</div>
    """,
    unsafe_allow_html=True,)
st.markdown("<div class='soft-divider'></div>", unsafe_allow_html=True)

st.markdown(
    """
<style>
/* BACKGROUND */
.stApp {
    background: linear-gradient(145deg,
        #caece1 0%,
        #ecddf3  20%,
        #ecddf3 100%
    );
}
/* Main container spacing */
.block-container { padding-top: 5 rem; padding-bottom: 2rem; }

/* Headings */
h1, h2, h3 { letter-spacing: -0.02em; color: #0F172A; }

.card {
  background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(255,255,255,0.85));
  border: 2px solid rgba(37,99,235,0.15);
  border-radius: 15px;
  padding: 10px 18px;
}
.card-title { font-weight: 800; font-size: 1.05rem; margin-bottom: 0.25rem; }
.card-sub { color: rgba(15,23,42,0.75); font-size: 0.92rem; margin-bottom: 0.2rem; }
.card-title1 { font-weight: 800; font-size: 3rem; margin-bottom: 0.25rem; text-align: center; }
.card-sub1 { color: rgba(15,23,42,0.75); font-size: 0.92rem; margin-bottom: 0.2rem; text-align: center; }

.soft-divider {
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(37,99,235,0.4), transparent);
  margin: 0.5rem 0;
}

/* Dataframe */
[data-testid="stDataFrame"] {
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid rgba(37,99,235,0.2);
}

/* Sidebar gradient */
section[data-testid="stSidebar"] {
  background: linear-gradient(190deg, #0a296d, #502362);
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] span {
  color: #F8FAFC !important;
}

/* Inputs in sidebar: keep readable */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] select,
section[data-testid="stSidebar"] textarea {
  color: #0F172A !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] span {
  color: #0F172A !important;   /* HITAM */
}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
  background-color: #FFFFFF !important;
  border-radius: 10px !important;
}
/* Metric cards look nicer */
[data-testid="stMetric"] {
  background: rgba(255,255,255,0.75);
  border: 1px solid rgba(37,99,235,0.15);
  border-radius: 14px;
  padding: 10px 12px;
}
.sidebar-logo,
.sidebar-logo * {
  align-items: center;
  text-align: center;
}
.sidebar-logo img {
  margin: 0 auto; 
  display: block;
  width: 150px;
  height: auto;
}
.sidebar-title {
  margin-top: 0.2rem;
  font-size: 1.05rem;
  font-weight: 700;
  color: #F8FAFC;
  text-align: center;
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 0.1rem !important;
}
.sidebar-logo {
  margin-top: -2.5rem !important;
}
</style>
    """,
    unsafe_allow_html=True,
)

# CONSTANTS
LIKERT_CHOICES = ["Sangat Setuju", "Setuju", "Netral", "Kurang Setuju", "Tidak Setuju"]
LIKERT_MAP = {
    "Sangat Setuju": 5,
    "Setuju": 4,
    "Netral": 3,
    "Kurang Setuju": 2,
    "Tidak Setuju": 1,
}
BIN_MAP = {"ya": 1, "tidak": 0, "1": 1, "0": 0, 1: 1, 0: 0, True: 1, False: 0}

# LOAD BUNDLE
@st.cache_resource
def load_bundle(path: str):
    b = joblib.load(path)
    return b["model"], b["encoder"], b["columns"]

try:
    model, le, FEATURE_COLUMNS = load_bundle("model_prediksisiswa.pkl")
except Exception as e:
    st.error("Gagal memuat model_prediksisiswa.pkl (bundle). Pastikan file ada di folder yang sama dengan app.py")
    st.exception(e)
    st.stop()

COL_KELAS = "KELAS" if "KELAS" in FEATURE_COLUMNS else ("Kelas" if "Kelas" in FEATURE_COLUMNS else None)
COL_UMUR  = "UMUR"  if "UMUR"  in FEATURE_COLUMNS else ("Umur"  if "Umur"  in FEATURE_COLUMNS else None)

if COL_KELAS is None:
    st.error("Bundle tidak punya kolom KELAS/Kelas. Pastikan saat training ada kolom kelas.")
    st.stop()

def find_nilai_col(cols):
    for c in cols:
        lc = str(c).lower()
        if "nilai" in lc and ("rapor" in lc or "rapot" in lc or "raport" in lc):
            return c
    return None

COL_NILAI = find_nilai_col(FEATURE_COLUMNS)

# HELPERS
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

def is_binary_question(colname: str) -> bool:
    lc = str(colname).lower()
    return ("prestasi" in lc) or ("ya/tidak" in lc) or ("ya tidak" in lc)

def show_feature_importance(model, cols, top_n=10):
    if not hasattr(model, "feature_importances_"):
        st.info("Model tidak punya feature_importances_.")
        return
    imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    top = imp.head(top_n).reset_index()
    top.columns = ["Fitur", "Importance"]
    st.markdown(
        "<div class='card'><div class='card-title'>Fitur Paling Berpengaruh</div>"
        "<div class='card-sub'>Nilai besar = fitur sering dipakai untuk split pada pohon.</div></div>",
        unsafe_allow_html=True
    )
    st.dataframe(top, use_container_width=True, hide_index=True)

def preprocess_for_model(df_input: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df_input)

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom kurang: {missing}")

    # encode kelas
    df[COL_KELAS] = df[COL_KELAS].astype(str).str.strip().str.upper()
    unknown = set(df[COL_KELAS].unique()) - set(le.classes_)
    if unknown:
        raise ValueError(f"KELAS tidak dikenali encoder: {list(unknown)} | Valid: {list(le.classes_)}")
    df[COL_KELAS] = le.transform(df[COL_KELAS])

    # umur
    if COL_UMUR and COL_UMUR in df.columns:
        df[COL_UMUR] = pd.to_numeric(df[COL_UMUR], errors="raise").astype(int)

    # konversi lainnya (Likert/biner/numerik)
    for c in FEATURE_COLUMNS:
        if c == COL_KELAS:
            continue
        if COL_UMUR and c == COL_UMUR:
            continue

        if pd.api.types.is_numeric_dtype(df[c]):
            continue

        s = df[c].astype(str).str.strip()

        # likert
        if s.isin(LIKERT_MAP.keys()).all():
            df[c] = s.map(LIKERT_MAP).astype(int)
            continue

        # biner
        low = s.str.lower()
        if low.isin(["ya", "tidak", "1", "0"]).all():
            df[c] = low.map(BIN_MAP).astype(int)
            continue

        df[c] = pd.to_numeric(df[c], errors="raise")

    return df[FEATURE_COLUMNS]

def predict_df(df_ready: pd.DataFrame):
    pred = model.predict(df_ready)
    prob = model.predict_proba(df_ready) if hasattr(model, "predict_proba") else None
    return pred, prob

def make_template_df():
    row = {}
    for c in FEATURE_COLUMNS:
        if c == COL_KELAS:
            row[c] = le.classes_[0]
        elif COL_UMUR and c == COL_UMUR:
            row[c] = 15
        elif COL_NILAI and c == COL_NILAI:
            row[c] = 80
        else:
            row[c] = "tidak" if is_binary_question(c) else "Netral"
    return pd.DataFrame([row])

def build_row_from_inputs(kelas, umur, nilai, answers: dict):
    row = {c: ("tidak" if is_binary_question(c) else "Netral") for c in FEATURE_COLUMNS}
    row[COL_KELAS] = kelas
    if COL_UMUR:
        row[COL_UMUR] = umur
    if COL_NILAI:
        row[COL_NILAI] = nilai
    for k, v in answers.items():
        row[k] = v
    return pd.DataFrame([row])

## SIDEBAR
logo_base64 = get_image_base64("prds.png")
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-logo">
            <img src="data:image/png;base64,{logo_base64}">
            <div class="sidebar-title">Sistem Prediksi</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("<div class='soft-divider'></div>", unsafe_allow_html=True)

    mode = st.radio("Mode", ["Prediksi Individu", "Prediksi CSV"], index=0)
    st.markdown("## Identitas Siswa")
    kelas = st.selectbox("Kelas", list(le.classes_), index=0)
    umur = st.number_input("Umur", min_value=10, max_value=25, value=15) if COL_UMUR else None
    nilai = st.number_input("Nilai Rapot", min_value=0, max_value=100, value=80) if COL_NILAI else None
    show_probs = st.toggle("Tampilkan probabilitas", value=True)

# MAIN
base_cols = [COL_KELAS] + ([COL_UMUR] if COL_UMUR else []) + ([COL_NILAI] if COL_NILAI else [])
base_cols = [c for c in base_cols if c is not None]
questionnaire_cols = [c for c in FEATURE_COLUMNS if c not in base_cols]

def render_question(colname: str):
    if is_binary_question(colname):
        return st.selectbox(colname, ["ya", "tidak"], index=1)
    return st.selectbox(colname, LIKERT_CHOICES, index=2)

# MODE: INDIVIDU
if mode == "Prediksi Individu":
    st.subheader("Siswa Baru")
    with st.form("form_individu", clear_on_submit=False):
        st.markdown(
            "<div class='card'><div class='card-title'>Kuesioner Siswa</div>" 
            "<div class='card-sub'>Isi jawaban sesuai kondisi siswa.</div>",
            unsafe_allow_html=True,
        )

        left_col, right_col = st.columns(2, gap="large")
        answers = {}
        half = (len(questionnaire_cols) + 1) // 2
        left_q = questionnaire_cols[:half]
        right_q = questionnaire_cols[half:]

        with left_col:
            for c in left_q:
                answers[c] = render_question(c)

        with right_col:
            for c in right_q:
                answers[c] = render_question(c)

        submitted = st.form_submit_button("Prediksi", use_container_width=True)

    if submitted:
        try:
            df_input = build_row_from_inputs(kelas, umur, nilai, answers)
            df_ready = preprocess_for_model(df_input)
            pred, prob = predict_df(df_ready)
            pred_val = int(pred[0])

            st.header("Hasil Prediksi")

            # Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Kelas", str(kelas))
            m2.metric("Umur", "-" if umur is None else int(umur))
            m3.metric("Nilai Rapot", "-" if nilai is None else int(nilai))

            # Prediction card with colored border
            if pred_val == 1:
                st.markdown(
                    "<div class='card' style='border-left:6px solid #22C55E'>"
                    "✅ <b>Prediksi:</b> Ya (Melanjutkan ke MA Assa'idiyyah)"
                    "</div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    "<div class='card' style='border-left:6px solid #F59E0B'>"
                    "⚠️ <b>Prediksi:</b> Tidak (Tidak Melanjutkan ke MA Assa'idiyyah)"
                    "</div>",
                    unsafe_allow_html=True
                )

            # Probabilities
            if prob is not None and show_probs:
                st.header("Probabilitas")
                st.write(f" **Ya** : **{prob[0][1]*100:.2f}%**")
                st.write(f" **Tidak** : **{prob[0][0]*100:.2f}%**")

        except Exception as e:
            st.error("Terjadi error saat preprocessing/prediksi.")
            st.exception(e)

# MODE: CSV
else:
    st.subheader("Massal (Upload File CSV)")

    template_df = make_template_df()
    template_csv = template_df.to_csv(index=False).encode("utf-8")

    a, b = st.columns([1, 1.6], vertical_alignment="center")
    with a:
        st.download_button(
            "⬇️ Download Template CSV",
            data=template_csv,
            file_name="template_prediksi_siswa.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with b:
        st.markdown(
            "<div class='card'><div class='card-title'>📌 Panduan CSV</div>"
            "<div class='card-sub'>Gunakan template agar nama kolom sesuai fitur model. Isi beberapa baris siswa lalu upload kembali.</div></div>",
            unsafe_allow_html=True
        )

    file = st.file_uploader("Upload file CSV", type=["csv"])

    if file is not None:
        try:
            df_csv = pd.read_csv(file)
            df_csv = normalize_columns(df_csv)

            st.markdown("<div class='card'><div class='card-title'>Preview Data</div>",
                        unsafe_allow_html=True)
            st.dataframe(df_csv.head(5), use_container_width=True)

            df_ready = preprocess_for_model(df_csv)
            pred, prob = predict_df(df_ready)

            result = df_csv.copy()
            result["Prediksi_Label"] = np.where(pred == 1, "ya", "tidak")

            if prob is not None:
                result["Prob_YA"] = prob[:, 1]
                result["Prob_TIDAK"] = prob[:, 0]

            st.markdown("<div class='soft-divider'></div>", unsafe_allow_html=True)
            st.subheader("Hasil Prediksi")
            st.dataframe(result, use_container_width=True)

            # === RINGKASAN JUMLAH PREDIKSI (YA/TIDAK) ===
            count_ya = int((result["Prediksi_Label"] == "ya").sum())
            count_tidak = int((result["Prediksi_Label"] == "tidak").sum())
            total = int(len(result))

            st.markdown("<div class='soft-divider'></div>", unsafe_allow_html=True)
            st.subheader("Ringkasan Prediksi")

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Data", total)
            c2.metric("Jumlah Prediksi YA", count_ya)
            c3.metric("Jumlah Prediksi TIDAK", count_tidak)

            # (opsional) tampilkan juga tabel kecil biar rapi
            summary_df = pd.DataFrame({
                "Label": ["ya", "tidak"],
                "Jumlah": [count_ya, count_tidak]
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.markdown("<div class='soft-divider'></div>", unsafe_allow_html=True)
            show_feature_importance(model, FEATURE_COLUMNS, top_n=15)

        except Exception as e:
            st.error("Terjadi error saat membaca/preprocess/prediksi CSV.")
            st.exception(e)

st.markdown("<div class='soft-divider'></div>", unsafe_allow_html=True)
st.caption("© 2026 Projek TA Tiaraledi.  —  Sistem ini digunakan sebagai decision support dan tidak menggantikan keputusan pihak sekolah.")


