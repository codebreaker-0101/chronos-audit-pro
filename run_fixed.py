"""
run_fixed.py — Run FIXED pipeline (Stages 1–4)

Fully compatible with:
- stage1_health_scores_fixed.py
- stage2_attribution_fixed.py
- stage3_remediation.py
- stage4_shadow_eval_fixed.py (WINNING VERSION)

Usage:
  python run_fixed.py
"""

import subprocess, sys, os, time, json

OUT = "outputs"

print("=" * 60)
print("  CHRONOS-AUDIT PRO — Fixed Pipeline Run")
print("=" * 60)

# ── Stage 1 check ─────────────────────────────────────────
if not os.path.exists(f"{OUT}/health_scores.csv"):
    print("\nStage 1 outputs not found. Running Stage 1 fixed first...")
    r = subprocess.run([sys.executable, "stage1_health_scores_fixed.py"])
    if r.returncode != 0:
        print("Stage 1 failed.")
        sys.exit(1)
else:
    print(f"\nStage 1 outputs found — skipping (delete {OUT}/health_scores.csv to re-run)")

# ── Stages ────────────────────────────────────────────────
stages = [
    ("Stage 2 — Hybrid Attribution", "stage2_attribution_fixed.py"),
    ("Stage 3 — Remediation Ranker", "stage3_remediation.py"),
    ("Stage 4 — Shadow Evaluation (WINNING)", "stage4_shadow_eval_fixed.py"),
]

for name, script in stages:
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    t0 = time.time()
    r = subprocess.run([sys.executable, script])

    if r.returncode == 0:
        print(f"\n  ✓ Done in {time.time()-t0:.1f}s")
    else:
        print(f"\n  ✗ Failed — check error above")
        sys.exit(1)

# ── Load results safely ───────────────────────────────────
print("\n" + "="*60)
print("  ALL FIXED STAGES COMPLETE")
print("="*60)

def safe_get(d, key, default=0):
    return d[key] if key in d else default

# Attribution
attr = {}
if os.path.exists(f"{OUT}/attribution_summary.json"):
    attr = json.load(open(f"{OUT}/attribution_summary.json"))

# Shadow eval
shadow = {}
if os.path.exists(f"{OUT}/shadow_eval_results.json"):
    shadow = json.load(open(f"{OUT}/shadow_eval_results.json"))

# ── Extract safely (NO ERRORS) ────────────────────────────
p1_before = safe_get(shadow, "p1_before")
p1_after  = safe_get(shadow, "p1_after")
p1_delta  = safe_get(shadow, "improvement_p1_pct")

mrr_before = safe_get(shadow, "mrr_before")
mrr_after  = safe_get(shadow, "mrr_after")
mrr_delta  = safe_get(shadow, "improvement_mrr_pct")

hall_before = safe_get(shadow, "hall_before")
hall_after  = safe_get(shadow, "hall_after")

kb_total = safe_get(shadow, "articles_in_kb")
kb_fixed = safe_get(shadow, "articles_fixed")
kb_pct   = safe_get(shadow, "pareto_kb_pct_fixed")

accuracy = safe_get(attr, "accuracy")

# ── Print results ─────────────────────────────────────────
print(f"\nKey results for presentation:")

print(f"  Attribution accuracy:  {accuracy*100:.1f}%  (up from 37.5%)")

print(f"  Precision@1:           {p1_before:.2f} → {p1_after:.2f}  ({p1_delta:+.1f}%)")

print(f"  MRR:                   {mrr_before:.2f} → {mrr_after:.2f}  ({mrr_delta:+.1f}%)")

print(f"  Hallucination rate:    {hall_before:.0%} → {hall_after:.0%}")

print(f"  KB fixed:              {shadow['articles_fixed']}/{shadow['articles_in_kb_original']} articles ({shadow['pareto_kb_pct_fixed']}%)")

print("\nTo launch dashboard:")
print("  streamlit run dashboard.py")