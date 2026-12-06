"""Urdu podcast emotion predictor (Streamlit). Code + model weights only; no project data lives in this repo."""
import io, json, time
from pathlib import Path
import altair as alt
import numpy as np, pandas as pd, torch, torch.nn as nn
import streamlit as st
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).parent
REQUIRED = ["start_s", "transcript"]
torch.set_num_threads(max(1, torch.get_num_threads()))

class MLP(nn.Module):                      # identical to the notebook
    def __init__(self, d, k, hidden=256, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, k))
    def forward(self, x): return self.net(x)

@st.cache_resource(show_spinner="Loading the text encoder and classifier (once)...")
def load_models():
    cfg = json.load(open(HERE / "model_config.json"))
    ck = torch.load(HERE / "emotion_model.pt", map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    enc = AutoModel.from_pretrained(cfg["encoder"]).eval()
    mlp = MLP(ck["d_in"], len(ck["classes"]), ck["hidden"], ck["p"])
    mlp.load_state_dict(ck["state_dict"]); mlp.eval()
    return cfg, ck, tok, enc, mlp

@torch.inference_mode()
def predict(texts, cfg, ck, tok, enc, mlp, progress, bs=16):
    order = np.argsort([len(t) for t in texts])
    emb = np.zeros((len(texts), ck["d_in"]), np.float32)
    for n, i in enumerate(range(0, len(texts), bs)):
        idx = order[i:i + bs]
        b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
        h = enc(**b).last_hidden_state
        if cfg["pool"] == "cls": v = h[:, 0]
        else:
            m = b["attention_mask"].unsqueeze(-1).float(); v = (h * m).sum(1) / m.sum(1)
        emb[idx] = v.numpy()
        progress.progress(min((i + bs) / len(texts), 1.0), text=f"Embedding clips {min(i + bs, len(texts))}/{len(texts)}")
    x = (torch.tensor(emb) - ck["mean"]) / ck["std"]
    P = torch.softmax(mlp(x), 1).numpy()
    return P

st.set_page_config(page_title="Urdu Podcast Emotions", layout="wide")
st.title("Emotion trends in an Urdu podcast episode")
st.caption("Upload a transcribed episode CSV (columns `start_s` and `transcript`). The model predicts an emotion for each clip from its text.")
up = st.file_uploader("Episode CSV", type=["csv"])

if up is not None:
    raw = up.getvalue()
    try: df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except Exception as e:
        st.error(f"Could not read the file as CSV: {e}"); st.stop()
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        df["transcript"] = df["human_transcript"]
        st.info("No `transcript` column found, so `human_transcript` is used as the text.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error(f"Missing required column(s): {', '.join(missing)}. The CSV must contain at least: {', '.join(REQUIRED)}. Found: {', '.join(map(str, df.columns))}")
        st.stop()
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    if df["start_s"].isna().any():
        st.error("Column `start_s` must be numeric (seconds from the start of the episode). Some values are not numbers."); st.stop()
    if df.empty:
        st.error("The CSV has no rows."); st.stop()
    texts = df["transcript"].fillna("").astype(str).tolist()
    if sum(t.strip() == "" for t in texts):
        st.warning(f"{sum(t.strip() == '' for t in texts)} clip(s) have an empty transcript; their prediction is unreliable.")

    cfg, ck, tok, enc, mlp = load_models()
    t0 = time.time(); bar = st.progress(0.0, text="Starting...")
    P = predict(texts, cfg, ck, tok, enc, mlp, bar)
    bar.empty(); st.success(f"Predicted {len(df)} clips in {time.time() - t0:.1f} s")

    out = df.copy()
    out["predicted_emotion"] = np.array(ck["classes"])[P.argmax(1)]
    out["confidence"] = P.max(1).round(3)
    out["minute"] = (out["start_s"] / 60).round(2)
    out["bin_start_min"] = (out["start_s"] // cfg["bin_s"] * cfg["bin_s"] / 60).astype(int)

    st.subheader("Predicted emotion per clip")
    show = [c for c in ["segment_id", "start_s", "speaker", "transcript", "predicted_emotion", "confidence"] if c in out.columns]
    st.dataframe(out[show], use_container_width=True, height=320)
    st.download_button("Download predictions (CSV)", out.drop(columns=["minute", "bin_start_min"]).to_csv(index=False).encode("utf-8-sig"),
                       file_name="emotion_predictions.csv", mime="text/csv")

    st.subheader(f"Emotion trend: share of each emotion per {cfg['bin_s'] // 60}-minute bin")
    sh = pd.crosstab(out["bin_start_min"], out["predicted_emotion"], normalize="index").reset_index().melt("bin_start_min", var_name="emotion", value_name="share")
    st.altair_chart(alt.Chart(sh).mark_line(point=True).encode(
        x=alt.X("bin_start_min:Q", title="minute from start"), y=alt.Y("share:Q", title="share of clips"),
        color="emotion:N", tooltip=["bin_start_min", "emotion", alt.Tooltip("share:Q", format=".2f")]).properties(height=340), use_container_width=True)
    stacked = alt.Chart(sh).mark_area().encode(x=alt.X("bin_start_min:Q", title="minute from start"), y=alt.Y("share:Q", stack="normalize"),
                                               color="emotion:N").properties(height=200)
    st.altair_chart(stacked, use_container_width=True)

    st.subheader("Per-clip emotion timeline")
    st.altair_chart(alt.Chart(out).mark_circle(size=70).encode(
        x=alt.X("minute:Q", title="minute from start"), y=alt.Y("predicted_emotion:N", title=None), color="predicted_emotion:N",
        tooltip=["minute", "predicted_emotion", "confidence", alt.Tooltip("transcript:N")]).properties(height=320), use_container_width=True)
else:
    st.info("Waiting for a CSV with columns `start_s` and `transcript`.")
