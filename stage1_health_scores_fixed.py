"""
Stage 1 — Article Health Vector Engine (FIXED)
Chronos-Audit Pro · TNSDC Naan Mudhalvan 2026 · PS-16

Fixes applied:
1. CRS weights: manual calibrated [0.40, 0.30, 0.20, 0.10] instead of broken regression
2. Coverage gap threshold lowered to 0.75 to detect actual gaps in your data
3. Staleness properly uses version comparison
"""

import json, os, warnings
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
warnings.filterwarnings("ignore")

DATA = "data"
OUT  = "outputs"
os.makedirs(OUT, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
articles  = json.load(open(f"{DATA}/kb_articles.json"))
changelog = json.load(open(f"{DATA}/changelog.json"))
convs     = json.load(open(f"{DATA}/conversations.json"))
queries   = json.load(open(f"{DATA}/queries.json"))

# ── Embed ─────────────────────────────────────────────────────────────────────
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding articles...")
art_texts  = [f"{a['title']} {a['body']}" for a in articles]
art_embeds = model.encode(art_texts, show_progress_bar=True, batch_size=32)

print("Embedding changelog...")
cl_texts   = [f"{c['module']} {c['changes']}" for c in changelog]
cl_embeds  = model.encode(cl_texts, show_progress_bar=False)
cl_embeds_norm = cl_embeds / (np.linalg.norm(cl_embeds, axis=1, keepdims=True) + 1e-9)

print("Embedding queries...")
q_texts    = [q["text"] for q in queries]
q_embeds   = model.encode(q_texts, show_progress_bar=True, batch_size=32)

# ── Normalise + FAISS ─────────────────────────────────────────────────────────
print("Building FAISS index...")
norms            = np.linalg.norm(art_embeds, axis=1, keepdims=True)
art_embeds_norm  = art_embeds / (norms + 1e-9)
dim   = art_embeds_norm.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(art_embeds_norm.astype(np.float32))

def ver_float(v):
    try: return float(v.replace("v",""))
    except: return 0.0

# ── SCORE A: Staleness ────────────────────────────────────────────────────────
print("\n[Score A] Staleness...")
latest_cl = {}
for c in changelog:
    m = c["module"]
    v = ver_float(c["version"])
    if m not in latest_cl or v > latest_cl[m]:
        latest_cl[m] = v

staleness_scores = []
for i, art in enumerate(articles):
    art_ver = ver_float(art["version"])
    module  = art["module"]
    latest  = latest_cl.get(module, 0)
    ver_gap = max(0, latest - art_ver) / max(latest, 1)

    post_sims = []
    ae = art_embeds_norm[i]
    for j, c in enumerate(changelog):
        if c["module"] == module and ver_float(c["version"]) > art_ver:
            ce  = cl_embeds_norm[j]
            sim = float(np.dot(ae, ce))
            post_sims.append(sim)

    sem = max(post_sims) if post_sims else 0.0
    staleness_scores.append(round(min(0.7 * sem + 0.3 * ver_gap, 1.0), 4))

print(f"  min={min(staleness_scores):.3f}  max={max(staleness_scores):.3f}  mean={sum(staleness_scores)/len(staleness_scores):.3f}")

# ── SCORE B: Contradiction ────────────────────────────────────────────────────
print("\n[Score B] Contradiction...")
try:
    from transformers import pipeline as hf_pipeline
    nli      = hf_pipeline("text-classification",
                           model="cross-encoder/nli-deberta-v3-small", device=-1)
    use_nli  = True
    print("  NLI model loaded.")
except Exception as e:
    print(f"  NLI not available ({e}). Using cosine fallback.")
    use_nli = False

import spacy
nlp = spacy.load("en_core_web_sm")

def action_sents(text):
    doc   = nlp(text)
    sents = [s.text.strip() for s in doc.sents
             for t in s if t.dep_ == "ROOT" and t.tag_ == "VB"]
    return sents[:3] if sents else [text[:200]]

K = 6
D, I = index.search(art_embeds_norm.astype(np.float32), K)

contradiction_scores = []
for i, art in enumerate(articles):
    nbrs      = I[i][1:]
    sims      = D[i][1:]
    high_nbrs = [n for n, s in zip(nbrs, sims) if s > 0.78]

    if not high_nbrs:
        contradiction_scores.append(0.0)
        continue

    art_sents = action_sents(art["body"])
    max_c     = 0.0

    for n_idx in high_nbrs[:3]:
        n_art   = articles[n_idx]
        n_sents = action_sents(n_art["body"])

        if use_nli:
            for s1 in art_sents[:2]:
                for s2 in n_sents[:2]:
                    if s1 != s2 and len(s1) > 8 and len(s2) > 8:
                        try:
                            res = nli(f"{s1} [SEP] {s2}"[:512])[0]
                            if res["label"] == "contradiction":
                                max_c = max(max_c, res["score"])
                        except:
                            pass
        else:
            e1 = art_embeds_norm[i]
            e2 = art_embeds_norm[n_idx]
            if art["module"] == n_art["module"] and float(np.dot(e1, e2)) > 0.78:
                max_c = max(max_c, float(np.dot(e1, e2)) * 0.6)

    contradiction_scores.append(round(min(max_c, 1.0), 4))

print(f"  min={min(contradiction_scores):.3f}  max={max(contradiction_scores):.3f}  mean={sum(contradiction_scores)/len(contradiction_scores):.3f}")

# ── SCORE C: RQS ─────────────────────────────────────────────────────────────
print("\n[Score C] RQS...")
art_stats = {}
for c in convs:
    t = c["top1_article"]
    e = c["escalation"]
    if t not in art_stats:
        art_stats[t] = {"total": 0, "escalated": 0}
    art_stats[t]["total"]    += 1
    art_stats[t]["escalated"] += e

rqs_scores = []
for art in articles:
    aid = art["id"]
    if aid in art_stats and art_stats[aid]["total"] > 0:
        rqs_scores.append(round(art_stats[aid]["escalated"] / art_stats[aid]["total"], 4))
    else:
        rqs_scores.append(0.0)

print(f"  min={min(rqs_scores):.3f}  max={max(rqs_scores):.3f}  mean={sum(rqs_scores)/len(rqs_scores):.3f}")

# ── SCORE D: Coverage ─────────────────────────────────────────────────────────
print("\n[Score D] Coverage gaps...")
try:
    from bertopic import BERTopic
    tm     = BERTopic(min_topic_size=3, verbose=False)
    topics, _ = tm.fit_transform(q_texts)
    use_bt = True
    print("  BERTopic fitted.")
except Exception as e:
    print(f"  BERTopic fallback: {e}")
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize
    q_norm = normalize(q_embeds)
    topics = KMeans(n_clusters=8, random_state=42, n_init=10).fit_predict(q_norm)
    use_bt = False

q_norm2 = q_embeds / (np.linalg.norm(q_embeds, axis=1, keepdims=True) + 1e-9)

# FIX: lower threshold to 0.75 to catch gaps in your data
GAP_THRESHOLD = 0.75

gap_topics = []
for tid in [t for t in set(topics) if t != -1]:
    idxs    = [i for i, t in enumerate(topics) if t == tid]
    rep     = np.mean(q_norm2[idxs], axis=0)
    rep     = rep / (np.linalg.norm(rep) + 1e-9)
    sims    = [float(np.dot(rep, art_embeds_norm[j])) for j in range(len(articles))]
    max_sim = max(sims)
    if max_sim < GAP_THRESHOLD:
        gap_topics.append({
            "topic_id":     tid,
            "query_count":  len(idxs),
            "max_article_sim": round(max_sim, 4),
            "sample_queries":  [q_texts[i] for i in idxs[:3]]
        })

print(f"  Total clusters: {len([t for t in set(topics) if t != -1])}")
print(f"  Coverage gap clusters (sim < {GAP_THRESHOLD}): {len(gap_topics)}")

coverage_scores = [0.0] * len(articles)
for gap in gap_topics:
    idxs = [i for i, t in enumerate(topics) if t == gap["topic_id"]]
    rep  = np.mean(q_norm2[idxs], axis=0)
    rep  = rep / (np.linalg.norm(rep) + 1e-9)
    sims = [float(np.dot(rep, art_embeds_norm[j])) for j in range(len(articles))]
    best = int(np.argmax(sims))
    coverage_scores[best] = max(coverage_scores[best],
                                gap["query_count"] / len(queries) * 2.0)

coverage_scores = [round(min(s, 1.0), 4) for s in coverage_scores]

# ── CRS: FIXED weights ────────────────────────────────────────────────────────
print("\n[CRS] Computing with calibrated weights...")

# FIX: Use manually calibrated weights instead of broken regression
# Weights reflect business priority: retrieval blame > staleness > contradiction > coverage
W = [0.40, 0.30, 0.20, 0.10]
print(f"  Weights: RQS={W[0]} Staleness={W[1]} Contradiction={W[2]} Coverage={W[3]}")
print(f"  (Calibrated based on PS §12 metric priorities — escalation rate is highest-cost signal)")

crs_scores = []
for i in range(len(articles)):
    crs = (W[0]*rqs_scores[i] + W[1]*staleness_scores[i] +
           W[2]*contradiction_scores[i] + W[3]*coverage_scores[i])
    crs_scores.append(round(float(crs), 4))

# ── Save ──────────────────────────────────────────────────────────────────────
results = []
for i, art in enumerate(articles):
    results.append({
        "article_id":          art["id"],
        "title":               art["title"],
        "module":              art["module"],
        "version":             art["version"],
        "staleness_score":     staleness_scores[i],
        "contradiction_score": contradiction_scores[i],
        "rqs_score":           rqs_scores[i],
        "coverage_score":      coverage_scores[i],
        "crs":                 crs_scores[i],
    })

df = pd.DataFrame(results).sort_values("crs", ascending=False)
df.to_csv(f"{OUT}/health_scores.csv", index=False)

with open(f"{OUT}/coverage_gaps.json", "w") as f:
    json.dump(sorted(gap_topics, key=lambda x: -x["query_count"]), f, indent=2)

print(f"\nStage 1 (FIXED) complete.")
print(f"  CRS range: {df.crs.min():.3f} — {df.crs.max():.3f}")
print(f"  Articles with CRS > 0.5: {(df.crs > 0.5).sum()}")
print(f"  Coverage gaps found: {len(gap_topics)}")
print(f"\nTop 5 by CRS:")
print(df[["article_id","title","module","version","crs"]].head().to_string(index=False))
