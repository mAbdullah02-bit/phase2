# Phase 2 — what is in this folder and how to finish by 6 Dec

| File | Purpose |
|---|---|
| `Phase2_Urdu_Emotion_Genre.ipynb` | The whole experiment: Tasks 1–4, the advanced component, and the model export for Task 5 |
| `app/` | Streamlit app (`app.py`, `requirements.txt`) — code only, no data |
| `report/report.tex` | 4-page IEEE two-column skeleton (Overleaf: upload as `report.tex`) |

## Order of work (about 2 days)
1. **Colab -> GPU runtime.** Upload the notebook. Put the complete Phase 2 CSVs (the ones the instructor releases with `human_label`, `human_transcript`, `genre`) in your Drive and set `DATA_DIR` in the config cell. On Kaggle, set it to `/kaggle/input/...` and skip the Drive cell.
2. **Run all.** About 40–70 min on a T4. Embeddings are cached in `emb_cache/` (copy that folder to Drive so a restart doesn't repeat it). Tables and figures land in `outputs/`.
3. **Read the printed output of the first cells before trusting anything:** the Qwen class list and the human->Qwen mapping (edit `H2Q_BASE` if you disagree), the number of human-labelled clips/episodes, and the per-seed split sizes.
4. **Fill in the markdown cells** that say "fill in": embedding discussion, error analysis (>= 10 rows from `outputs/t2_error_analysis_examples.csv`), the negative/surprising result.
5. **Deploy the app** (Task 5). The notebook writes `app/emotion_model.pt` + `app/model_config.json` and a held-out `app_demo/demo_episode.csv`.
   * Streamlit Community Cloud: push the `app/` folder (code + weights only, never the CSVs) to a GitHub repo and deploy `app.py`. If the chosen encoder is too big for the free tier, set `DEPLOY_KEY = "minilm"` (small, multilingual) before the export cell and re-run it.
   * Free tunnel from Colab (fallback):
     ```
     !pip -q install streamlit
     !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cf && chmod +x cf
     !nohup streamlit run app/app.py --server.port 8501 > st.log 2>&1 &
     !./cf tunnel --url http://localhost:8501     # prints a public https://....trycloudflare.com link
     ```
   * Upload `app_demo/demo_episode.csv` to the running app, take the screenshot for the report, and also test the error message with a CSV missing `transcript`.
6. **Report:** paste numbers from `outputs/*.csv`; use `t2_best_confusion.png`, one trend figure, and the app screenshot. 4 pages max.

## Mapping to the marking scheme
| Marks | Where |
|---|---|
| T1 (12) | 2+ encoders and pooling comparison, original vs corrected transcript (cosine + downstream F1), AE plots + silhouette |
| T2 (16) | both label sets, kappa + confusion matrix, 12 vs 7 class, per-class F1, error analysis |
| T3 (12) | clip vs episode (avg prob and majority vote), episode-level split, per-genre F1 + confusions |
| T4 (14) | 5-min bin trends with bootstrap CI (Qwen and human), transition matrices, permutation tests + Qwen/human disagreement |
| T5 (8) | `app/` |
| Advanced (8) | focal loss + class-balanced sampler, written from scratch; rare-class table |
| Standards | hypothesis H1, baseline (LR) + ablations (loss/sampler, encoder, text variant, qwen_sub control), 3 seeds, Qwen/human columns |

## Things both of you must be able to explain in the viva
* The seed changes **both** the episode split and the network init, so the std in the tables includes split variance.
* Evaluation is on human labels of held-out *reviewed* clips. Qwen-trained models are scored in the 12-class space (they can never predict classes Qwen lacks) **and** in Qwen's coarse space.
* `qwen_sub` separates "Qwen labels are worse" from "Qwen simply has more data".
* The encoder is chosen on the same held-out episodes as the final numbers (state it as a limitation).
* The sarcastic -> neutral mapping and the other human->Qwen mappings are assumptions.
* Focal loss = `(1-p_t)^gamma * CE`; the sampler draws each clip with probability proportional to `count^-0.5` of its class.

## What was and wasn't tested
The pipeline logic (loading, dedup, splits, label mapping, metrics, trends, transitions, permutation tests, tables, plots) was run end to end on a synthetic dataset with the same columns. The PyTorch parts (MLP/AE training, real model downloads) and the Streamlit app could not be run where this was written, so expect to fix small things on the first Colab run. If a cell errors, paste the traceback and I'll fix it.
