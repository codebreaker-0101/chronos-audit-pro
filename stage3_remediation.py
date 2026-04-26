"""
Stage 3 — Remediation Ranker + Surgical Diff Generator
Chronos-Audit Pro · TNSDC Naan Mudhalvan 2026 · PS-16

Produces the prioritised remediation report with:
- Action verbs: UPDATE / MERGE / DEPRECATE / CREATE
- LLM-style surgical diff for top UPDATE articles
"""

import json, os
import pandas as pd
import numpy as np

DATA = "data"
OUT  = "outputs"

# ── Clean update helper ───────────────────────────────────────────────────────
def apply_update_clean(article, cl):
    base = article["body"]

    # Basic cleanup of old wording
    cleaned = base.replace("manual", "").replace("old", "")

    # Create clean updated content
    updated = f"{cleaned.strip()} Updated as per {cl['version']}: {cl['changes']}."

    return updated

# ── Load data ─────────────────────────────────────────────────────────────────
articles   = json.load(open(f"{DATA}/kb_articles.json"))
changelog  = json.load(open(f"{DATA}/changelog.json"))
scores_df  = pd.read_csv(f"{OUT}/health_scores.csv")
gaps       = json.load(open(f"{OUT}/coverage_gaps.json"))
attr_df    = pd.read_csv(f"{OUT}/attribution_results.csv") if \
             os.path.exists(f"{OUT}/attribution_results.csv") else pd.DataFrame()

art_lookup = {a["id"]: a for a in articles}
cl_lookup  = {}  # module → list of changelog entries (newest first)
for c in sorted(changelog, key=lambda x: x["version"], reverse=True):
    m = c["module"]
    if m not in cl_lookup:
        cl_lookup[m] = []
    cl_lookup[m].append(c)

# ── Assign action verbs ───────────────────────────────────────────────────────
def assign_action(row, attr_df):
    crs        = row["crs"]
    mode       = None

    if not attr_df.empty:
        # Look up most common predicted mode for this article
        art_attrs = attr_df[attr_df["top1_article"] == row["article_id"]]
        if not art_attrs.empty:
            mode = art_attrs["predicted_mode"].mode().iloc[0]

    staleness  = row["staleness_score"]
    contradict = row["contradiction_score"]

    if mode == "Coverage" or row["coverage_score"] > 0.3:
        return "CREATE"
    if crs > 0.5 and (staleness > 0.4 or mode == "Staleness"):
        return "UPDATE"
    if crs > 0.4 and (contradict > 0.5 or mode == "Contradiction"):
        return "MERGE"
    if crs < 0.2 and contradict > 0.3:
        return "DEPRECATE"
    if staleness > 0.3:
        return "UPDATE"
    return "MONITOR"

scores_df["action"] = scores_df.apply(
    lambda row: assign_action(row, attr_df), axis=1
)

# ── Generate surgical diff (no LLM needed — rule-based) ──────────────────────
def generate_diff(article, cl_lookup):
    """
    Finds the most relevant changelog entry for the article's module
    and generates a mock surgical diff showing what likely changed.
    """
    if not article:
        return None, None, None
    module  = article["module"]
    art_ver = article["version"]
    entries = cl_lookup.get(module, [])

    # Find first changelog entry newer than article version
    def ver_float(v):
        try: return float(v.replace("v",""))
        except: return 0.0

    newer = [c for c in entries if ver_float(c["version"]) > ver_float(art_ver)]
    if not newer:
        return None, None, None

    # Most recent relevant changelog entry
    latest_cl = newer[0]
    cl_change = latest_cl["changes"]

    # Find most "stale" sentence in article body (heuristic: first step sentence)
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(article["body"])
        sents = list(doc.sents)
        outdated_sent = sents[0].text if sents else article["body"][:100]
    except:
        outdated_sent = article["body"].split(".")[0] if article["body"] else "Content"

    corrected_sent = f"{outdated_sent.rstrip('.')} — updated per changelog {latest_cl['version']}: {cl_change[:80]}."

    return latest_cl["version"], outdated_sent, corrected_sent

# ── Build remediation report ──────────────────────────────────────────────────
print("Building remediation report...")

remediation = []
for _, row in scores_df.iterrows():
    art = art_lookup.get(row["article_id"], {})
    if not art:
        cl_ver, outdated, corrected = None, None, None
    else:
        cl_ver, outdated, corrected = generate_diff(art, cl_lookup)

    remediation.append({
        "rank":               _ + 1,
        "article_id":         row["article_id"],
        "title":              row["title"],
        "module":             row["module"],
        "version":            row["version"],
        "crs":                round(row["crs"], 4),
        "staleness_score":    round(row["staleness_score"], 4),
        "contradiction_score":round(row["contradiction_score"], 4),
        "rqs_score":          round(row["rqs_score"], 4),
        "action":             row["action"],
        "changelog_conflict": cl_ver or "—",
        "outdated_sentence":  outdated or "—",
        "corrected_sentence": corrected or "—",
    })

rem_df = pd.DataFrame(remediation)
rem_df = rem_df.sort_values("crs", ascending=False).reset_index(drop=True)
rem_df["rank"] = range(1, len(rem_df)+1)

# Save
rem_df.to_csv(f"{OUT}/remediation_report.csv", index=False)

# ── Print summary ─────────────────────────────────────────────────────────────
print(f"\nRemediation Report Summary:")
print(f"  Total articles assessed: {len(rem_df)}")
for action in ["UPDATE","MERGE","DEPRECATE","CREATE","MONITOR"]:
    n = (rem_df["action"] == action).sum()
    print(f"  {action:10s}: {n} articles")

print(f"\nTop 10 highest-risk articles:")
cols = ["rank","article_id","title","module","version","crs","action"]
print(rem_df[cols].head(10).to_string(index=False))

print(f"\nTop UPDATE articles with surgical diff:")
updates = rem_df[rem_df["action"]=="UPDATE"].head(5)
for _, r in updates.iterrows():
    print(f"\n  [{r['article_id']}] {r['title']} (CRS={r['crs']:.3f})")
    print(f"  Changelog conflict: {r['changelog_conflict']}")
    print(f"  OUTDATED:   {r['outdated_sentence'][:100]}")
    print(f"  CORRECTED:  {r['corrected_sentence'][:100]}")

# Save coverage gap report
gap_report = []
for g in gaps:
    gap_report.append({
        "topic_id":       g["topic_id"],
        "query_count":    g["query_count"],
        "max_sim":        g["max_article_sim"],
        "sample_queries": " | ".join(g["sample_queries"][:2]),
        "action":         "CREATE",
        "article_brief":  f"New article needed for topic {g['topic_id']} — "
                          f"covering: {g['sample_queries'][0] if g['sample_queries'] else 'unknown'}"
    })

gap_df = pd.DataFrame(gap_report)
gap_df.to_csv(f"{OUT}/coverage_gap_report.csv", index=False)

print(f"\nStage 3 complete.")
print(f"  Saved: {OUT}/remediation_report.csv")
print(f"  Saved: {OUT}/coverage_gap_report.csv")
