# =====================================================================
# Where Did My Money Go?
# Aplikasi web sederhana untuk memprediksi perilaku pengeluaran
# (Low / Moderate / High Spending) dari pemasukan dan pengeluaran bulanan.
#
# Cara menjalankan:  python -m streamlit run app.py
# =====================================================================

import json
import numpy as np
import streamlit as st

st.set_page_config(page_title="Where Did My Money Go?", page_icon="💸")


# ---------------------------------------------------------------------
# 1. MEMUAT MODEL
# Model hasil training (train_model.py) disimpan di file JSON berisi
# angka-angka Logistic Regression. Jadi app ini tidak perlu scikit-learn.
# ---------------------------------------------------------------------
with open("models/model_params.json") as f:
    model = json.load(f)

# Batas antar kelas yang dipelajari model (dalam bentuk rasio, 0.375 = 37,5%)
batas_low_moderate = model["boundaries"][0][0]
batas_moderate_high = model["boundaries"][1][0]


def hitung_probabilitas(ratio):
    """Mengembalikan peluang tiap kelas, contoh: {'Low': 0.95, 'Moderate': 0.05, 'High': 0.0}"""
    # a. samakan skala input seperti saat training
    x = (ratio - model["scaler_mean"][0]) / model["scaler_scale"][0]

    # b. hitung skor tiap kelas (rumus Logistic Regression)
    skor = np.array(model["coef"])[:, 0] * x + np.array(model["intercept"])

    # c. ubah skor menjadi peluang (softmax) supaya totalnya 100%
    skor = skor - skor.max()
    peluang = np.exp(skor) / np.exp(skor).sum()

    return dict(zip(model["classes"], peluang))


def format_rupiah(angka):
    return "Rp" + f"{angka:,.0f}".replace(",", ".")


# ---------------------------------------------------------------------
# 2. PENGATURAN TAMPILAN (warna, emoji, teks penjelasan)
# ---------------------------------------------------------------------
WARNA = {"Low": "#10B981", "Moderate": "#F59E0B", "High": "#EF4444"}
EMOJI = {"Low": "🌱", "Moderate": "⚖️", "High": "🔥"}
ARTI = {
    "Low": "Your spending is small relative to your income. Most of your money stays with you.",
    "Moderate": "Your spending takes a balanced share of your income, with a reasonable amount left over.",
    "High": "Your spending takes up most of your income. Little is left for savings or surprises.",
}
URUTAN_KELAS = ["Low", "Moderate", "High"]

# CSS = kode untuk mengatur gaya tampilan (warna, bentuk, jarak)
st.markdown("""

<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');

/* Font dan warna latar */
html, body, .stApp, button, input { font-family: 'Poppins', sans-serif !important; }
.stApp { background: linear-gradient(160deg, #F6F4FF, #EAF4FF); }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 720px; padding-top: 0.5rem !important; }

/* Sembunyikan bar atas dan footer bawaan Streamlit */
header, footer, #MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"],
[class*="viewerBadge"] { display: none !important; }

/* Kotak judul di atas */
.header { background: linear-gradient(135deg, #4F46E5, #7C3AED, #EC4899); color: white;
          border-radius: 24px; padding: 28px; margin-bottom: 16px; }
.header h1 { margin: 0; font-size: 1.8rem; color: white; }
.header p { margin: 8px 0 0; opacity: 0.9; }

/* Kartu putih */
.card { background: white; border-radius: 18px; padding: 18px 20px; margin-bottom: 14px;
        box-shadow: 0 8px 24px -12px rgba(45, 42, 74, 0.3); }
.card h4 { margin: 0 0 10px; }

/* Kotak hasil prediksi */
.hasil { border-radius: 22px; padding: 24px; text-align: center; color: white; margin-bottom: 14px; }
.hasil .judul { font-size: 2rem; font-weight: 800; }

/* Tombol */
.stButton > button { width: 100%; border: 0; border-radius: 14px; padding: 12px 22px; font-weight: 700; font-size: 1.1rem;
                     color: white; background: linear-gradient(135deg, #4F46E5, #7C3AED); }
.stButton > button:hover { color: white; border: 0; }

/* Kartu angka (st.metric) */
[data-testid="stMetric"] { background: white; border-radius: 16px; padding: 12px 16px; min-height: 105px;
                           box-shadow: 0 8px 24px -12px rgba(45, 42, 74, 0.3); }

/* Ukuran angka: kecilkan angka ini kalau masih terpotong (font-size) */
[data-testid="stMetricValue"] { font-size: 1.2rem; }

/* Matikan pemotongan "..." supaya angka tampil utuh */
[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: normal; }

/* Bar skala pengeluaran */
.skala { position: relative; display: flex; height: 16px; border-radius: 99px; margin: 30px 0 8px; }
.penanda { position: absolute; top: -9px; width: 34px; height: 34px; margin-left: -17px;
           border-radius: 50%; background: white; border: 2px solid #2D2A4A; }
.label-penanda { position: absolute; top: -34px; margin-left: -20px; font-weight: 700; font-size: 0.8rem; }

/* Bar peluang tiap kelas */
.baris { display: flex; align-items: center; gap: 10px; margin: 8px 0; font-weight: 600; }
.baris .nama { width: 125px; }
.baris .bar { flex: 1; height: 12px; background: #EEEAF9; border-radius: 99px; overflow: hidden; }
.baris .isi { height: 100%; }
.baris .persen { width: 45px; text-align: right; }

/* Animasi: kartu hasil muncul dari kanan */
@keyframes masuk { from { opacity: 0; transform: translateX(30px); } to { opacity: 1; transform: none; } }
.hasil, .card { animation: masuk 0.5s ease; }
</style>

""", unsafe_allow_html=True)

# Catatan: teks HTML di bawah sengaja ditulis tanpa indentasi dan tanpa baris kosong,
# karena kalau menjorok 4 spasi, Streamlit menganggapnya sebagai blok kode.

st.markdown("""
<div class="header">
<h1>Where Did My Money Go? 💸</h1>
<p>Understand your spending behavior with AI. Enter your income and expenses, and the model
will tell you whether your spending is Low, Moderate, or High.</p>
</div>
""", unsafe_allow_html=True)

tab_prediksi, tab_model = st.tabs(["Analyze my spending", "About the model"])


# ---------------------------------------------------------------------
# 3. TAB 1: FORM INPUT DAN HASIL PREDIKSI
# ---------------------------------------------------------------------
def tampilkan_hasil(income, expenses, kategori):
    """Menampilkan semua hasil prediksi (dipanggil setelah tombol ditekan)."""
    if income == 0:
        st.error("Monthly income must be greater than 0.")
        return

    # --- Hitung rasio dan prediksi ---
    ratio = expenses / income                      # contoh: 3.500.000 / 5.000.000 = 0.7
    peluang = hitung_probabilitas(ratio)
    prediksi = max(peluang, key=peluang.get)       # kelas dengan peluang terbesar
    warna = WARNA[prediksi]
    sisa = income - expenses

    # --- Kotak hasil utama ---
    st.markdown(f"""
<div class="hasil" style="background: linear-gradient(135deg, {warna}, {warna}CC);">
<div style="font-size: 2.5rem;">{EMOJI[prediksi]}</div>
<div>Predicted classification</div>
<div class="judul">{prediksi} Spending</div>
<div>Model confidence: {peluang[prediksi] * 100:.0f}%</div>
</div>
""", unsafe_allow_html=True)

    st.write(ARTI[prediksi])

    if expenses > income:
        st.warning("Your expenses are larger than your income. The model has never seen "
                   "such a case in its training data, so treat this result as indicative only.")

    # --- Tiga kartu angka ---
    kolom1, kolom2, kolom3 = st.columns(3)
    kolom1.metric("Income", format_rupiah(income))
    kolom2.metric("Expenses", format_rupiah(expenses), f"{ratio * 100:.0f}% of income", delta_color="off")
    kolom3.metric("Remaining", format_rupiah(sisa))

    # --- Bar skala: di mana posisi kamu di antara Low, Moderate, High ---
    lebar_low = batas_low_moderate * 100
    lebar_moderate = (batas_moderate_high - batas_low_moderate) * 100
    lebar_high = (1 - batas_moderate_high) * 100
    posisi = min(ratio, 1) * 100                   # maksimal 100% supaya penanda tidak keluar bar

    st.markdown(f"""
<div class="card">
<h4>Where you sit on the spending scale</h4>
<div class="skala">
<div style="width: {lebar_low}%; background: {WARNA['Low']}; border-radius: 99px 0 0 99px;"></div>
<div style="width: {lebar_moderate}%; background: {WARNA['Moderate']};"></div>
<div style="width: {lebar_high}%; background: {WARNA['High']}; border-radius: 0 99px 99px 0;"></div>
<div class="label-penanda" style="left: {posisi}%;">{ratio * 100:.0f}%</div>
<div class="penanda" style="left: {posisi}%;"></div>
</div>
Low: below {batas_low_moderate * 100:.0f}% &nbsp;|&nbsp;
Moderate: {batas_low_moderate * 100:.0f}% to {batas_moderate_high * 100:.0f}% &nbsp;|&nbsp;
High: above {batas_moderate_high * 100:.0f}%
</div>
""", unsafe_allow_html=True)

    # --- Bar peluang tiap kelas ---
    isi_bar = ""
    for kelas in URUTAN_KELAS:
        persen = peluang[kelas] * 100
        isi_bar += f"""<div class="baris">
<div class="nama">{EMOJI[kelas]} {kelas}</div>
<div class="bar"><div class="isi" style="width: {persen}%; background: {WARNA[kelas]};"></div></div>
<div class="persen">{persen:.0f}%</div>
</div>"""

    st.markdown(f'<div class="card"><h4>Probability for each class</h4>{isi_bar}</div>',
                unsafe_allow_html=True)

    # --- Penjelasan batas dalam rupiah ---
    st.info(
        f"With an income of {format_rupiah(income)}, the model considers spending "
        f"below {format_rupiah(income * batas_low_moderate)} as Low, "
        f"{format_rupiah(income * batas_low_moderate)} to {format_rupiah(income * batas_moderate_high)} as Moderate, "
        f"and above {format_rupiah(income * batas_moderate_high)} as High."
    )

    # --- Rincian pengeluaran per kategori ---
    # Bagian ini hanya perhitungan biasa (bukan Machine Learning).
    if expenses > 0:
        isi_kategori = ""
        for nama, jumlah in kategori.items():
            persen = jumlah / expenses * 100       # porsi kategori terhadap total pengeluaran
            isi_kategori += f"""<div class="baris">
<div class="nama">{nama}</div>
<div class="bar"><div class="isi" style="width: {persen}%; background: #7C3AED;"></div></div>
<div class="persen">{persen:.0f}%</div>
</div>"""

        st.markdown(f'<div class="card"><h4>Spending breakdown</h4>{isi_kategori}</div>',
                    unsafe_allow_html=True)

        # Cari kategori terbesar. Kalau ada beberapa kategori yang sama besar, semuanya ditampilkan.
        jumlah_terbesar = max(kategori.values())
        daftar_terbesar = [nama for nama, jumlah in kategori.items() if jumlah == jumlah_terbesar]
        persen_terbesar = jumlah_terbesar / expenses * 100

        if len(daftar_terbesar) == 1:
            st.write(f"- Your biggest category is **{daftar_terbesar[0]}** "
                     f"({persen_terbesar:.0f}% of your expenses).")
        else:
            nama_gabungan = ", ".join(daftar_terbesar[:-1]) + " and " + daftar_terbesar[-1]
            st.write(f"- Your biggest categories are **{nama_gabungan}** "
                     f"({persen_terbesar:.0f}% of your expenses each).")

    st.caption("The category breakdown is shown for your information. "
               "The classification above is based on your total expenses compared with your income.")


with tab_prediksi:
    # session_state = "memori" Streamlit antar klik.
    # Dipakai untuk mengingat apakah tombol Predict sudah pernah ditekan.
    if "sudah_prediksi" not in st.session_state:
        st.session_state["sudah_prediksi"] = False
    sudah_prediksi = st.session_state["sudah_prediksi"]

    # Sebelum prediksi: halaman sempit dan di tengah (720px).
    # Sesudah prediksi : halaman dilebarkan (1200px) supaya muat dua kolom.
    # Ubah angka ini kalau mau lebih lebar atau lebih sempit.
    lebar_halaman = "1200px" if sudah_prediksi else "720px"
    st.markdown("<style>.block-container, [data-testid='stMainBlockContainer'] "
                "{ max-width: " + lebar_halaman + " !important; }</style>", unsafe_allow_html=True)

    # Sesudah prediksi: kiri = form, kanan = hasil. (Di HP, kolom otomatis tersusun ke bawah.)
    if sudah_prediksi:
        kolom_form, kolom_hasil = st.columns(2, gap="large")
    else:
        kolom_form = st.container()
        kolom_hasil = None

    # --- Form input ---
    # "key" dipakai supaya isian tidak hilang saat tampilan berpindah ke dua kolom.
    with kolom_form:
        income = st.number_input("Monthly income (Rp)", min_value=0, value=5000000, step=100000, key="income")
        st.caption("= " + format_rupiah(income))

        # Pengeluaran dipecah per kategori, lalu dijumlahkan menjadi total pengeluaran
        st.markdown("**Monthly expenses by category**")
        food = st.number_input("Food (Rp)", min_value=0, value=1000000, step=50000, key="food")
        st.caption("= " + format_rupiah(food))
        transportation = st.number_input("Transportation (Rp)", min_value=0, value=500000, step=50000, key="transportation")
        st.caption("= " + format_rupiah(transportation))
        shopping = st.number_input("Shopping (Rp)", min_value=0, value=1000000, step=50000, key="shopping")
        st.caption("= " + format_rupiah(shopping))
        entertainment = st.number_input("Entertainment (Rp)", min_value=0, value=500000, step=50000, key="entertainment")
        st.caption("= " + format_rupiah(entertainment))
        other = st.number_input("Other (Rp)", min_value=0, value=500000, step=50000, key="other")
        st.caption("= " + format_rupiah(other))

        expenses = food + transportation + shopping + entertainment + other
        st.markdown("**Total expenses: " + format_rupiah(expenses) + "**")

        if st.button("Predict my spending behavior"):
            st.session_state["sudah_prediksi"] = True
            st.rerun()                                 # muat ulang halaman supaya tampil dua kolom

    # --- Hasil (hanya muncul setelah tombol pernah ditekan) ---
    if kolom_hasil is not None:
        with kolom_hasil:
            kategori = {"Food": food, "Transportation": transportation, "Shopping": shopping,
                        "Entertainment": entertainment, "Other": other}
            tampilkan_hasil(income, expenses, kategori)


# ---------------------------------------------------------------------
# 4. TAB 2: PENJELASAN MODEL
# ---------------------------------------------------------------------
with tab_model:
    st.subheader("About the model")
    st.write(
        f"The classifier is a **{model['model_name']}** trained on a survey in which 68 respondents "
        "labelled 8 income/expense scenarios as Low, Moderate or High Spending (544 labelled examples). "
        "Its only input is the **expense ratio** (total expenses divided by income). "
        "The category breakdown in the form is not a model input, "
        "because the survey data did not contain them."
    )

    kolom1, kolom2, kolom3 = st.columns(3)
    kolom1.metric("Macro-F1 (unseen cases)", f"{model['loco_f1_macro']:.3f}")
    kolom2.metric("Hold-out accuracy", f"{model['holdout_accuracy']:.3f}")
    kolom3.metric("Max possible accuracy", f"{model['ceiling_accuracy']:.3f}")
    st.caption("The maximum possible accuracy is limited because respondents did not always "
               "agree on the label of the same scenario.")

    st.image("outputs/probability_curve.png", caption="How the model's probabilities change with the expense ratio")
    st.image("outputs/confusion_matrix.png", caption="Confusion matrix")
    st.image("outputs/model_comparison.png", caption="Comparison of the algorithms")

    st.subheader("Limitations")
    st.markdown("""
- The labels reflect the opinions of 68 respondents, mostly students aged 20 or younger.
- Only 8 scenarios were rated, so no example lies between 25% and 50% or between 50% and 75% of income. The exact class boundaries are therefore estimates.
- The model classifies spending relative to income. It is not financial advice.
""")