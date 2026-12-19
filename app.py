"""
Where Did My Money Go?  -  Personal Spending Behavior Classification
Jalankan:  streamlit run app.py
"""
import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Where Did My Money Go?", page_icon="💸", layout="centered")

# ----------------------------------------------------------------- Model (tanpa scikit-learn)
with open("models/model_params.json") as f:
    ARTIFACT = json.load(f)
CLASSES = ["Low", "Moderate", "High"]          # urutan tampilan
BOUNDS = ARTIFACT["boundaries"]                # [[rasio, kelas_sebelum, kelas_sesudah], ...]


def predict_proba(ratio: float) -> dict:
    """Logistic Regression multinomial: standardisasi -> skor linear -> softmax."""
    x = (ratio - ARTIFACT["scaler_mean"][0]) / ARTIFACT["scaler_scale"][0]
    logits = np.array(ARTIFACT["coef"])[:, 0] * x + np.array(ARTIFACT["intercept"])
    e = np.exp(logits - logits.max())
    return dict(zip(ARTIFACT["classes"], e / e.sum()))


def boundary(from_cls: str, to_cls: str):
    for r, a, b in BOUNDS:
        if a == from_cls and b == to_cls:
            return r
    return None


def rp(x: float) -> str:
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def html(s: str):
    """Render HTML satu baris (menghindari markdown mengira baris berindent = code block)."""
    st.markdown(" ".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


# ----------------------------------------------------------------- Tema & CSS
COLORS = {"Low": "#10B981", "Moderate": "#F59E0B", "High": "#EF4444"}
EMOJI = {"Low": "🌱", "Moderate": "⚖️", "High": "🔥"}
MEANING = {
    "Low": "Your spending is small relative to your income. Most of your money stays with you.",
    "Moderate": "Your spending takes a balanced share of your income, with a reasonable amount left over.",
    "High": "Your spending takes up most of your income. Little is left for savings or surprises.",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input { font-family: 'Poppins', 'Segoe UI', sans-serif !important; }seram
.stApp { background: linear-gradient(160deg, #F6F4FF 0%, #EAF4FF 55%, #F6F4FF 100%); }
/* sembunyikan bar atas (Fork, GitHub, menu), garis dekorasi, footer, dan badge hosting */
#MainMenu, footer, header, [data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stAppDeployButton,
[class*="viewerBadge"], [class*="profileContainer"] { display: none !important; visibility: hidden !important; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 720px; }

/* hero */
.hero { background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #EC4899 120%);
        border-radius: 26px; padding: 30px 28px; color: #fff; margin-bottom: 18px;
        box-shadow: 0 18px 40px -16px rgba(79,70,229,.65); position: relative; overflow: hidden; }
.hero:after { content:""; position:absolute; right:-40px; top:-40px; width:180px; height:180px;
              background: rgba(255,255,255,.12); border-radius: 50%; }
.hero h1 { margin: 0; font-size: 1.9rem; font-weight: 800; line-height: 1.2; color:#fff; }
.hero p  { margin: 8px 0 0; opacity: .9; font-size: .98rem; }
.chip { display:inline-block; background: rgba(255,255,255,.18); padding: 4px 12px; border-radius: 99px;
        font-size: .75rem; font-weight: 600; margin-bottom: 12px; letter-spacing:.3px; }

/* cards */
.card { background:#fff; border-radius: 20px; padding: 20px 22px; box-shadow: 0 10px 30px -14px rgba(45,42,74,.25);
        border: 1px solid rgba(124,58,237,.08); margin-bottom: 14px; }
.card h4 { margin: 0 0 10px; font-size: .95rem; font-weight: 700; color:#2D2A4A; }
.sub { color:#7B7899; font-size:.82rem; }

/* inputs */
.stNumberInput label p { font-weight: 600; color:#2D2A4A; font-size:.92rem; }
.stNumberInput input { border-radius: 14px !important; font-weight: 600; font-size: 1.05rem; }
div[data-baseweb="input"] { border-radius: 14px !important; background:#fff; }
.stButton > button { width:100%; border:0; border-radius: 16px; padding: 14px 0; font-weight: 700; font-size: 1rem;
        background: linear-gradient(135deg, #4F46E5, #7C3AED); color:#fff;
        box-shadow: 0 12px 24px -10px rgba(79,70,229,.7); transition: transform .15s ease; }
.stButton > button:hover { transform: translateY(-2px); color:#fff; border:0; }
.stButton > button:active { transform: translateY(0); }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(255,255,255,.7); padding: 6px; border-radius: 16px; }
.stTabs [data-baseweb="tab"] { border-radius: 12px; padding: 8px 16px; font-weight: 600; }
.stTabs [aria-selected="true"] { background: #EDE9FE; color:#4F46E5; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* result */
.result { border-radius: 24px; padding: 26px 20px; text-align:center; color:#fff; margin: 6px 0 14px;
          box-shadow: 0 18px 36px -16px var(--c); background: linear-gradient(135deg, var(--c), var(--c2)); }
.result .e { font-size: 2.6rem; line-height:1; }
.result .l { font-size: .8rem; opacity:.9; letter-spacing:.6px; text-transform:uppercase; margin-top:6px; }
.result .t { font-size: 2.1rem; font-weight: 800; line-height:1.15; }
.result .c { display:inline-block; margin-top:10px; background: rgba(255,255,255,.22); padding: 4px 14px;
             border-radius: 99px; font-size:.82rem; font-weight:600; }

/* stats */
.stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 14px; }
.stat { background:#fff; border-radius: 18px; padding: 14px 16px; box-shadow: 0 10px 30px -14px rgba(45,42,74,.25); }
.stat .k { font-size:.75rem; color:#7B7899; font-weight:600; text-transform:uppercase; letter-spacing:.4px; }
.stat .v { font-size:1.15rem; font-weight:700; color:#2D2A4A; margin-top:2px; }
.stat .s { font-size:.78rem; color:#7B7899; }

/* meter */
.meter { position:relative; height: 16px; border-radius: 99px; overflow: visible; display:flex; margin: 26px 0 8px; }
.meter .z { height:100%; }
.meter .z:first-child { border-radius: 99px 0 0 99px; } .meter .z:last-of-type { border-radius: 0 99px 99px 0; }
.pin { position:absolute; top:-9px; transform: translateX(-50%); width: 34px; height: 34px; border-radius: 50%;
       background:#fff; border: 5px solid #2D2A4A; box-shadow: 0 6px 14px rgba(0,0,0,.25); }
.pin-label { position:absolute; top:-34px; transform: translateX(-50%); font-size:.75rem; font-weight:700;
             color:#2D2A4A; white-space:nowrap; }
.mlabels { display:flex; justify-content:space-between; font-size:.74rem; color:#7B7899; font-weight:600; }

/* prob bars */
.pb { display:flex; align-items:center; gap:10px; margin: 9px 0; font-size:.88rem; font-weight:600; color:#2D2A4A; }
.pb .n { width: 86px; } .pb .b { flex:1; height: 12px; background:#EEEAF9; border-radius:99px; overflow:hidden; }
.pb .f { height:100%; border-radius:99px; } .pb .p { width: 44px; text-align:right; }

.note { background:#EEF2FF; border-radius: 16px; padding: 14px 16px; font-size:.88rem; color:#3B3A66; }
.note b { color:#4F46E5; }
.lim li { margin-bottom: 6px; color:#3B3A66; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------- Hero
html("""
<div class="hero">
  <span class="chip">AI-POWERED · MACHINE LEARNING</span>
  <h1>Where Did My Money Go? 💸</h1>
  <p>Understand your spending behavior with AI. Enter your income and expenses, and the model tells you
  whether your spending is Low, Moderate, or High.</p>
</div>
""")

tab_app, tab_model = st.tabs(["✨ Analyze my spending", "🧠 About the model"])

# ----------------------------------------------------------------- Tab 1
with tab_app:
    income = st.number_input("Monthly income (Rp)", min_value=0, value=5_000_000, step=100_000, format="%d")
    st.caption(f"= {rp(income)}")
    expenses = st.number_input("Monthly expenses (Rp)", min_value=0, value=3_500_000, step=100_000, format="%d")
    st.caption(f"= {rp(expenses)}")

    if st.button("Predict my spending behavior", type="primary"):
        if income <= 0:
            st.error("Monthly income must be greater than 0.")
        else:
            ratio = expenses / income
            proba = predict_proba(ratio)
            pred = max(proba, key=proba.get)
            col = COLORS[pred]

            html(f"""
            <div class="result" style="--c:{col};--c2:{col}CC">
              <div class="e">{EMOJI[pred]}</div>
              <div class="l">Predicted classification</div>
              <div class="t">{pred} Spending</div>
              <div class="c">Model confidence: {proba[pred]*100:.0f}%</div>
            </div>
            """)
            html(f'<div class="card"><div style="color:#3B3A66;font-size:.95rem">{MEANING[pred]}</div></div>')

            if expenses > income:
                st.warning("Your expenses are larger than your income. The model has never seen "
                           "such a case in its training data, so treat this result as indicative only.")

            html(f"""
            <div class="stats">
              <div class="stat"><div class="k">Income</div><div class="v">{rp(income)}</div></div>
              <div class="stat"><div class="k">Expenses</div><div class="v">{rp(expenses)}</div>
                   <div class="s">{ratio*100:.0f}% of income</div></div>
              <div class="stat"><div class="k">Remaining</div>
                   <div class="v" style="color:{'#EF4444' if income-expenses<0 else '#2D2A4A'}">{rp(income-expenses)}</div></div>
            </div>
            """)

            # Meter: posisi rasio pengeluaran di antara zona Low / Moderate / High
            b1, b2 = boundary("Low", "Moderate"), boundary("Moderate", "High")
            if b1 and b2:
                pos = min(max(ratio, 0), 1) * 100
                over = " (over 100%)" if ratio > 1 else ""
                html(f"""
                <div class="card"><h4>Where you sit on the spending scale</h4>
                  <div class="meter">
                    <div class="z" style="width:{b1*100:.1f}%;background:{COLORS['Low']}"></div>
                    <div class="z" style="width:{(b2-b1)*100:.1f}%;background:{COLORS['Moderate']}"></div>
                    <div class="z" style="width:{(1-b2)*100:.1f}%;background:{COLORS['High']}"></div>
                    <div class="pin-label" style="left:{pos:.1f}%">{ratio*100:.0f}%{over}</div>
                    <div class="pin" style="left:{pos:.1f}%"></div>
                  </div>
                  <div class="mlabels"><span>0%</span><span>Low</span><span>{b1*100:.0f}%</span>
                    <span>Moderate</span><span>{b2*100:.0f}%</span><span>High</span><span>100%</span></div>
                </div>
                """)

            bars = "".join(
                f'<div class="pb"><div class="n">{EMOJI[c]} {c}</div>'
                f'<div class="b"><div class="f" style="width:{proba[c]*100:.1f}%;background:{COLORS[c]}"></div></div>'
                f'<div class="p">{proba[c]*100:.0f}%</div></div>' for c in CLASSES)
            html(f'<div class="card"><h4>Probability for each class</h4>{bars}</div>')

            if b1 and b2:
                html(f"""
                <div class="note">With an income of <b>{rp(income)}</b>, the model considers spending
                <b>below {rp(income*b1)}</b> as Low, <b>{rp(income*b1)} – {rp(income*b2)}</b> as Moderate,
                and <b>above {rp(income*b2)}</b> as High.</div>
                """)

# ----------------------------------------------------------------- Tab 2
with tab_model:
    html(f"""
    <div class="card"><h4>How it works</h4>
      <div style="color:#3B3A66;font-size:.92rem">The classifier is a <b>{ARTIFACT['model_name']}</b> trained on a
      survey in which 68 respondents labelled 8 income/expense scenarios as Low, Moderate or High Spending
      (544 labelled examples). Its only input is the <b>expense ratio</b> (expenses ÷ income).</div></div>
    <div class="stats">
      <div class="stat"><div class="k">Macro-F1 (unseen cases)</div><div class="v">{ARTIFACT['loco_f1_macro']:.3f}</div></div>
      <div class="stat"><div class="k">Hold-out accuracy</div><div class="v">{ARTIFACT['holdout_accuracy']:.3f}</div></div>
      <div class="stat"><div class="k">Max possible accuracy</div><div class="v">{ARTIFACT['ceiling_accuracy']:.3f}</div></div>
    </div>
    <div class="sub" style="margin:-4px 0 14px">The maximum possible accuracy is limited because respondents
    did not always agree on the label of the same scenario.</div>
    """)

    st.image("outputs/probability_curve.png", caption="How the model's probabilities change with the expense ratio")
    st.image("outputs/confusion_matrix.png", caption="Confusion matrix")
    st.image("outputs/model_comparison.png", caption="Comparison of the algorithms")

    html("""
    <div class="card"><h4>Limitations</h4><ul class="lim" style="padding-left:18px;margin:0">
      <li>The labels reflect the <b>opinions of 68 respondents</b>, mostly students aged 20 or younger.</li>
      <li>Only <b>8 scenarios</b> were rated, so no example lies between 25% and 50% or between 50% and 75%
          of income. The exact class boundaries are therefore estimates.</li>
      <li>The model classifies spending <i>relative to income</i>; it is not financial advice.</li>
    </ul></div>
    """)