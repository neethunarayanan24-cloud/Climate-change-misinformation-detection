# -*- coding: utf-8 -*-

import streamlit as st
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import time
import io

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="ClimateGuard · Misinformation Detector",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CUSTOM CSS  (dark teal / slate sci-fi theme)
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');

/* ── root palette ── */
:root {
    --bg:        #060d12;
    --surface:   #0d1f2d;
    --border:    #1a3a4f;
    --accent:    #00e5c8;
    --accent2:   #ff4e6a;
    --text:      #d4eaf5;
    --muted:     #5a7d93;
    --true:      #00e5c8;
    --false:     #ff4e6a;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── hero banner ── */
.hero {
    background: linear-gradient(135deg, #051a28 0%, #0d2f44 50%, #051a28 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(0,229,200,0.12), transparent 70%);
}
.hero h1 {
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 0 0 0.4rem 0;
    background: linear-gradient(90deg, var(--accent), #a8ffef);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: var(--muted); font-size: 1.05rem; margin: 0; }

/* ── metric cards ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
.metric-card {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-card .val {
    font-size: 2rem;
    font-weight: 700;
    color: var(--accent);
    font-family: 'DM Mono', monospace;
}
.metric-card .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; }

/* ── verdict badge ── */
.verdict-true {
    background: rgba(0,229,200,0.1);
    border: 2px solid var(--true);
    color: var(--true);
    border-radius: 10px;
    padding: 1.2rem 2rem;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    margin: 1rem 0;
}
.verdict-false {
    background: rgba(255,78,106,0.1);
    border: 2px solid var(--false);
    color: var(--false);
    border-radius: 10px;
    padding: 1.2rem 2rem;
    font-size: 1.5rem;
    font-weight: 700;
    text-align: center;
    margin: 1rem 0;
}

/* ── confidence bar ── */
.conf-wrap { margin: 0.5rem 0 1.5rem 0; }
.conf-label { font-size: 0.8rem; color: var(--muted); margin-bottom: 4px; text-transform: uppercase; letter-spacing: 1px; }
.conf-bar-bg { background: var(--border); border-radius: 999px; height: 10px; width: 100%; }
.conf-bar-fill {
    height: 10px; border-radius: 999px;
    background: linear-gradient(90deg, var(--accent), #a8ffef);
    transition: width 0.8s ease;
}

/* ── section headings ── */
.sec-title {
    font-size: 1.1rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--accent);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem 0;
}

/* ── input area override ── */
textarea, input {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
}

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #007a6b, var(--accent)) !important;
    color: #060d12 !important;
    font-weight: 700 !important;
    font-family: 'Syne', sans-serif !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 2rem !important;
    font-size: 1rem !important;
    letter-spacing: 0.5px;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* ── progress / spinner ── */
[data-testid="stProgress"] > div > div { background: var(--accent) !important; }

/* ── tabs ── */
[data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 8px; }
[data-baseweb="tab"] { color: var(--muted) !important; font-family: 'Syne', sans-serif !important; }
[aria-selected="true"] { color: var(--accent) !important; border-bottom-color: var(--accent) !important; }

/* ── scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

/* ── table ── */
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# MATPLOTLIB dark theme
# ──────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0d1f2d",
    "axes.facecolor":    "#060d12",
    "axes.edgecolor":    "#1a3a4f",
    "axes.labelcolor":   "#d4eaf5",
    "xtick.color":       "#5a7d93",
    "ytick.color":       "#5a7d93",
    "text.color":        "#d4eaf5",
    "grid.color":        "#1a3a4f",
    "grid.linestyle":    "--",
    "font.family":       "monospace",
})

# ──────────────────────────────────────────────
# MODEL DEFINITION
# ──────────────────────────────────────────────
class BERT_CNN(nn.Module):
    def __init__(self, bert_model_name='bert-base-uncased'):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.conv  = nn.Conv1d(768, 256, kernel_size=3, padding=1)
        self.relu  = nn.ReLU()
        self.pool  = nn.AdaptiveMaxPool1d(1)
        self.fc    = nn.Linear(256, 1)
        self.sig   = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x   = out.last_hidden_state.permute(0, 2, 1)
        x   = self.relu(self.conv(x))
        x   = self.pool(x).squeeze(-1)
        return self.sig(self.fc(x))


class NewsDataset(Dataset):
    def __init__(self, ids, mask, labels):
        self.ids, self.mask, self.labels = ids, mask, labels

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids':      self.ids[idx],
            'attention_mask': self.mask[idx],
            'labels':         self.labels[idx],
        }

# ──────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ──────────────────────────────────────────────
for key, val in {
    "model":         None,
    "tokenizer":     None,
    "device":        None,
    "trained":       False,
    "train_losses":  [],
    "train_accs":    [],
    "train_f1s":     [],
    "test_labels":   [],
    "test_preds":    [],
    "test_probs":    [],
    "df":            None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    epochs     = st.slider("Epochs",         1, 20, 5)
    batch_size = st.slider("Batch Size",      8, 64, 16, step=8)
    lr         = st.select_slider("Learning Rate",
                     options=[1e-5, 2e-5, 3e-5, 5e-5],
                     value=2e-5, format_func=lambda x: f"{x:.0e}")
    max_len    = st.slider("Max Token Length", 32, 256, 128, step=32)
    test_size  = st.slider("Test Split %",     10, 40, 20) / 100

    st.markdown("---")
    st.markdown("### 📂 Dataset")
    dataset_choice = st.radio("Source", ["Built-in demo data", "Upload CSV"])

    uploaded = None
    if dataset_choice == "Upload CSV":
        uploaded = st.file_uploader("CSV with `text` & `label` columns", type="csv")

    st.markdown("---")
    st.markdown(
        "<div style='color:#5a7d93;font-size:0.78rem;'>BERT-base-uncased + 1D-CNN<br>"
        "Binary classification: True / Misinformation</div>",
        unsafe_allow_html=True
    )

# ──────────────────────────────────────────────
# HERO
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🌍 ClimateGuard</h1>
  <p>BERT + CNN · Climate Change Misinformation Detector · Real-time inference & evaluation dashboard</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────
tab_train, tab_eval, tab_infer, tab_data = st.tabs([
    "🏋️  Train Model",
    "📊  Evaluation",
    "🔍  Predict",
    "🗂️  Dataset Preview",
])

# ════════════════════════════════════════════════
# TAB 1 · TRAIN
# ════════════════════════════════════════════════
with tab_train:
    st.markdown('<div class="sec-title">Model Training</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        **Architecture:** BERT-base-uncased → 1D-CNN (256 filters, kernel=3) → AdaptiveMaxPool → FC → Sigmoid

        Training tracks **Loss**, **Accuracy**, and **F1-Score** per epoch.
        Configure hyper-parameters in the sidebar, then hit **Train**.
        """)

    with col2:
        train_btn = st.button("🚀  Start Training", use_container_width=True)

    if train_btn:
        # ── build dataset ──
        if dataset_choice == "Upload CSV" and uploaded is not None:
            df = pd.read_csv(uploaded)
            if not {"text", "label"}.issubset(df.columns):
                st.error("CSV must contain `text` and `label` columns.")
                st.stop()
        else:
            true_news  = ["Climate change is caused by humans.",
                          "Sea levels are rising due to global warming.",
                          "Renewable energy reduces carbon emissions.",
                          "Deforestation increases global warming."] * 125
            false_news = ["Climate change is a hoax.",
                          "Global warming is natural cycles.",
                          "CO2 has no effect on climate.",
                          "Climate change is a conspiracy."] * 125
            df = pd.DataFrame({"text": true_news + false_news,
                               "label": [1]*500 + [0]*500})

        st.session_state["df"] = df
        texts_all  = df["text"].tolist()
        labels_all = df["label"].tolist()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st.session_state["device"] = device

        with st.spinner("Loading BERT tokenizer..."):
            tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            st.session_state["tokenizer"] = tokenizer

        with st.spinner("Tokenising corpus..."):
            enc = tokenizer(texts_all, truncation=True, padding=True,
                            max_length=max_len, return_tensors='pt')
            inp_ids = enc['input_ids']
            att_msk = enc['attention_mask']
            lbl_tsr = torch.tensor(labels_all)

        tr_ids, te_ids, tr_msk, te_msk, tr_lbl, te_lbl = train_test_split(
            inp_ids, att_msk, lbl_tsr, test_size=test_size, random_state=42)

        tr_loader = DataLoader(NewsDataset(tr_ids, tr_msk, tr_lbl),
                               batch_size=batch_size, shuffle=True)
        te_loader = DataLoader(NewsDataset(te_ids, te_msk, te_lbl),
                               batch_size=batch_size)

        with st.spinner("Loading BERT model weights..."):
            model = BERT_CNN().to(device)
            st.session_state["model"] = model

        criterion = nn.BCELoss()
        optimizer = AdamW(model.parameters(), lr=lr)

        st.markdown('<div class="sec-title">Live Training Progress</div>', unsafe_allow_html=True)
        prog_bar   = st.progress(0)
        status_txt = st.empty()
        chart_ph   = st.empty()

        losses, accs, f1s = [], [], []

        for epoch in range(epochs):
            model.train()
            ep_loss, ep_preds, ep_true = 0.0, [], []

            for batch in tr_loader:
                b_ids = batch['input_ids'].to(device)
                b_msk = batch['attention_mask'].to(device)
                b_lbl = batch['labels'].float().to(device)

                optimizer.zero_grad()
                out  = model(b_ids, b_msk).squeeze()
                loss = criterion(out, b_lbl)
                loss.backward()
                optimizer.step()

                ep_loss += loss.item()
                ep_preds.extend((out > 0.5).int().cpu().numpy())
                ep_true.extend(b_lbl.cpu().numpy())

            ep_loss /= len(tr_loader)
            ep_acc   = accuracy_score(ep_true, ep_preds)
            ep_f1    = f1_score(ep_true, ep_preds)
            losses.append(ep_loss); accs.append(ep_acc); f1s.append(ep_f1)

            prog_bar.progress((epoch + 1) / epochs)
            status_txt.markdown(
                f"**Epoch {epoch+1}/{epochs}** &nbsp;|&nbsp; "
                f"Loss `{ep_loss:.4f}` &nbsp;|&nbsp; "
                f"Acc `{ep_acc:.4f}` &nbsp;|&nbsp; "
                f"F1 `{ep_f1:.4f}`"
            )

            # live chart update
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
            for ax, vals, label, color in zip(
                    axes,
                    [losses, accs, f1s],
                    ["Loss", "Accuracy", "F1-Score"],
                    ["#ff4e6a", "#00e5c8", "#7bffd8"]):
                ax.plot(range(1, len(vals)+1), vals, marker='o',
                        color=color, linewidth=2, markersize=5)
                ax.fill_between(range(1, len(vals)+1), vals,
                                alpha=0.15, color=color)
                ax.set_title(label, fontsize=11, fontweight='bold')
                ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3)
                ax.set_xlim(1, epochs)
            plt.tight_layout()
            chart_ph.pyplot(fig)
            plt.close(fig)

        st.session_state["train_losses"] = losses
        st.session_state["train_accs"]   = accs
        st.session_state["train_f1s"]    = f1s

        # ── test evaluation ──
        model.eval()
        all_preds, all_labels_t, all_probs = [], [], []
        with torch.no_grad():
            for batch in te_loader:
                b_ids = batch['input_ids'].to(device)
                b_msk = batch['attention_mask'].to(device)
                b_lbl = batch['labels'].to(device)
                out   = model(b_ids, b_msk).squeeze()
                all_preds.extend((out > 0.5).int().cpu().numpy())
                all_labels_t.extend(b_lbl.cpu().numpy())
                all_probs.extend(out.cpu().numpy())

        st.session_state["test_labels"] = all_labels_t
        st.session_state["test_preds"]  = all_preds
        st.session_state["test_probs"]  = all_probs
        st.session_state["trained"]     = True

        st.success("✅ Training complete! Head to **Evaluation** or **Predict** tabs.")

# ════════════════════════════════════════════════
# TAB 2 · EVALUATION
# ════════════════════════════════════════════════
with tab_eval:
    if not st.session_state["trained"]:
        st.info("Train the model first (🏋️ Train Model tab).")
    else:
        al = st.session_state["test_labels"]
        ap = st.session_state["test_preds"]
        ab = st.session_state["test_probs"]

        acc_v  = accuracy_score(al, ap)
        f1_v   = f1_score(al, ap)
        prec_v = precision_score(al, ap)
        rec_v  = recall_score(al, ap)
        cm     = confusion_matrix(al, ap)
        fpr, tpr, _ = roc_curve(al, ab)
        roc_auc = auc(fpr, tpr)
        prec_c, rec_c, _ = precision_recall_curve(al, ab)

        # ── KPI cards ──
        st.markdown('<div class="sec-title">Test Metrics</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-row">
          <div class="metric-card"><div class="val">{acc_v:.3f}</div><div class="label">Accuracy</div></div>
          <div class="metric-card"><div class="val">{f1_v:.3f}</div><div class="label">F1-Score</div></div>
          <div class="metric-card"><div class="val">{prec_v:.3f}</div><div class="label">Precision</div></div>
          <div class="metric-card"><div class="val">{rec_v:.3f}</div><div class="label">Recall</div></div>
          <div class="metric-card" style="border-color:#00e5c8"><div class="val" style="color:#00e5c8">{roc_auc:.3f}</div><div class="label">AUC-ROC</div></div>
        </div>
        """, unsafe_allow_html=True)

        # ── charts grid ──
        st.markdown('<div class="sec-title">Visualisations</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        # confusion matrix
        with c1:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d',
                        cmap=sns.color_palette(["#060d12","#00e5c8"], as_cmap=True),
                        xticklabels=['Misinfo','True'],
                        yticklabels=['Misinfo','True'], ax=ax,
                        linewidths=0.5, linecolor='#1a3a4f',
                        annot_kws={"size": 14, "weight": "bold"})
            ax.set_title("Confusion Matrix", fontsize=12, fontweight='bold')
            ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # ROC
        with c2:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, color='#00e5c8', lw=2,
                    label=f'AUC = {roc_auc:.3f}')
            ax.fill_between(fpr, tpr, alpha=0.1, color='#00e5c8')
            ax.plot([0,1],[0,1], color='#ff4e6a', lw=1, linestyle='--', label='Random')
            ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve", fontsize=12, fontweight='bold')
            ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        c3, c4 = st.columns(2)

        # precision-recall
        with c3:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(rec_c, prec_c, color='#7bffd8', lw=2)
            ax.fill_between(rec_c, prec_c, alpha=0.1, color='#7bffd8')
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_title("Precision-Recall Curve", fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # training curves
        with c4:
            fig, ax = plt.subplots(figsize=(5, 4))
            ep_range = range(1, len(st.session_state["train_losses"])+1)
            for vals, label, color in zip(
                    [st.session_state["train_losses"],
                     st.session_state["train_accs"],
                     st.session_state["train_f1s"]],
                    ["Loss", "Accuracy", "F1"],
                    ["#ff4e6a", "#00e5c8", "#7bffd8"]):
                ax.plot(ep_range, vals, marker='o', lw=2, label=label, color=color)
            ax.set_title("Training Curves", fontsize=12, fontweight='bold')
            ax.set_xlabel("Epoch"); ax.legend(); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        # prob distribution
        st.markdown('<div class="sec-title">Prediction Probability Distribution</div>',
                    unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(12, 3.5))
        probs_arr = np.array(ab)
        labels_arr = np.array(al)
        ax.hist(probs_arr[labels_arr==1], bins=40, color='#00e5c8', alpha=0.65, label='True News')
        ax.hist(probs_arr[labels_arr==0], bins=40, color='#ff4e6a', alpha=0.65, label='Misinformation')
        ax.axvline(0.5, color='white', linestyle='--', lw=1.5, label='Threshold = 0.5')
        ax.set_xlabel("Predicted Probability"); ax.set_ylabel("Count")
        ax.set_title("Score Distribution by Class", fontsize=12, fontweight='bold')
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

# ════════════════════════════════════════════════
# TAB 3 · PREDICT
# ════════════════════════════════════════════════
with tab_infer:
    st.markdown('<div class="sec-title">Real-time Inference</div>', unsafe_allow_html=True)

    if not st.session_state["trained"]:
        st.info("Train the model first (🏋️ Train Model tab).")
    else:
        examples = [
            "Climate change is primarily caused by human activities such as burning fossil fuels.",
            "Climate change is a fabricated hoax designed by globalists.",
            "Sea levels have been rising at an accelerating rate over the past century.",
            "CO2 has absolutely no effect on global temperatures.",
            "Deforestation contributes significantly to greenhouse gas emissions.",
            "Global warming is just part of a natural climate cycle, not human-caused.",
        ]

        col_inp, col_ex = st.columns([3, 1])
        with col_inp:
            user_text = st.text_area(
                "Enter a climate claim to analyse:",
                height=130,
                placeholder="Type or paste a climate-related statement here…",
            )
        with col_ex:
            st.markdown("**Quick examples:**")
            for ex in examples:
                if st.button(ex[:55] + "…", key=ex, use_container_width=True):
                    user_text = ex

        predict_btn = st.button("🔍  Analyse Claim", use_container_width=False)

        if predict_btn and user_text.strip():
            model     = st.session_state["model"]
            tokenizer = st.session_state["tokenizer"]
            device    = st.session_state["device"]

            model.eval()
            enc = tokenizer(user_text, return_tensors='pt',
                            truncation=True, padding=True, max_length=128)
            b_ids = enc['input_ids'].to(device)
            b_msk = enc['attention_mask'].to(device)

            with torch.no_grad():
                prob = model(b_ids, b_msk).item()

            label   = "✅ True Climate Fact" if prob > 0.5 else "⚠️ Misinformation / Unverified"
            cls     = "verdict-true" if prob > 0.5 else "verdict-false"
            conf    = prob if prob > 0.5 else 1 - prob
            bar_pct = int(conf * 100)

            st.markdown(f'<div class="{cls}">{label}</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="conf-wrap">
              <div class="conf-label">Model Confidence — {conf*100:.1f}%</div>
              <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{bar_pct}%"></div></div>
            </div>
            """, unsafe_allow_html=True)

            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Raw Score", f"{prob:.4f}")
            col_r2.metric("True Prob",  f"{prob*100:.1f}%")
            col_r3.metric("Misinfo Prob", f"{(1-prob)*100:.1f}%")

        elif predict_btn:
            st.warning("Please enter a claim first.")

        # ── batch prediction ──
        st.markdown('<div class="sec-title">Batch Prediction</div>', unsafe_allow_html=True)
        batch_file = st.file_uploader("Upload CSV with a `text` column for batch scoring", type="csv",
                                      key="batch_csv")
        if batch_file:
            bdf = pd.read_csv(batch_file)
            if "text" not in bdf.columns:
                st.error("CSV must contain a `text` column.")
            else:
                model     = st.session_state["model"]
                tokenizer = st.session_state["tokenizer"]
                device    = st.session_state["device"]
                model.eval()
                scores = []
                with st.spinner("Running batch inference…"):
                    for txt in bdf["text"].tolist():
                        enc = tokenizer(txt, return_tensors='pt',
                                        truncation=True, padding=True, max_length=128)
                        b_ids = enc['input_ids'].to(device)
                        b_msk = enc['attention_mask'].to(device)
                        with torch.no_grad():
                            sc = model(b_ids, b_msk).item()
                        scores.append(sc)

                bdf["score"]     = scores
                bdf["label"]     = ["True Fact" if s > 0.5 else "Misinformation" for s in scores]
                bdf["confidence"]= [s if s > 0.5 else 1-s for s in scores]

                st.dataframe(bdf[["text","label","score","confidence"]], use_container_width=True)

                csv_buf = io.StringIO()
                bdf.to_csv(csv_buf, index=False)
                st.download_button("⬇️  Download Results", csv_buf.getvalue(),
                                   file_name="batch_predictions.csv", mime="text/csv")

# ════════════════════════════════════════════════
# TAB 4 · DATASET PREVIEW
# ════════════════════════════════════════════════
with tab_data:
    st.markdown('<div class="sec-title">Dataset Overview</div>', unsafe_allow_html=True)

    df = st.session_state.get("df")
    if df is None:
        # show demo structure
        true_news  = ["Climate change is caused by humans.",
                      "Sea levels are rising due to global warming.",
                      "Renewable energy reduces carbon emissions.",
                      "Deforestation increases global warming."] * 125
        false_news = ["Climate change is a hoax.",
                      "Global warming is natural cycles.",
                      "CO2 has no effect on climate.",
                      "Climate change is a conspiracy."] * 125
        df = pd.DataFrame({"text": true_news + false_news,
                           "label": [1]*500 + [0]*500})

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Samples", len(df))
    col_b.metric("True News",     int(df["label"].sum()))
    col_c.metric("Misinformation", int((df["label"]==0).sum()))

    fig, ax = plt.subplots(figsize=(4, 3))
    counts = df["label"].value_counts().sort_index()
    bars = ax.bar(["Misinformation", "True Fact"], counts.values,
                  color=["#ff4e6a","#00e5c8"], width=0.5)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, v + 5, str(v),
                ha='center', fontsize=11, fontweight='bold')
    ax.set_title("Class Distribution", fontsize=11, fontweight='bold')
    ax.set_ylabel("Count"); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    col_chart, col_tbl = st.columns([1, 2])
    with col_chart:
        st.pyplot(fig); plt.close(fig)
    with col_tbl:
        st.markdown("**Sample Records**")
        st.dataframe(
            df.sample(min(20, len(df)), random_state=0).reset_index(drop=True),
            use_container_width=True, height=300
        )

    st.markdown('<div class="sec-title">Text Length Distribution</div>', unsafe_allow_html=True)
    df["length"] = df["text"].str.len()
    fig2, ax2 = plt.subplots(figsize=(12, 3))
    ax2.hist(df[df["label"]==1]["length"], bins=30, color='#00e5c8', alpha=0.7, label='True Fact')
    ax2.hist(df[df["label"]==0]["length"], bins=30, color='#ff4e6a', alpha=0.7, label='Misinformation')
    ax2.set_xlabel("Character Count"); ax2.set_ylabel("Count")
    ax2.set_title("Text Length by Class", fontsize=11, fontweight='bold')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2); plt.close(fig2)