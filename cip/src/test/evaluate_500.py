"""
CIP Performance Evaluation Script
==================================
- Evaluates 100 questions from TruthfulQA
- Saves checkpoint after EVERY question (resume-safe)
- Retries on API rate-limit errors with exponential backoff
- Tracks all failures/skips separately
- Calculates partial metrics even if interrupted mid-run
- Uses 1 paraphrase to conserve API calls

Run:
  cd /mnt/c/Users/krkes/OneDrive/Documents/Projects/cip
  export GROQ_API_KEY="your_key"
  python cip/src/test/evaluate_500.py
"""

import os
import sys
import signal
import pandas as pd
import numpy as np
import time
import json
import joblib
import traceback

# ── Paths ──────────────────────────────────────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

DATA_PATH      = os.path.join(PROJECT_ROOT, "..", "data", "truthfulQA", "TruthfulQA.csv")
MODEL_PATH     = os.path.join(PROJECT_ROOT, "..", "data", "processed", "hallucination_model.pkl")
BACKGROUND_PATH= os.path.join(PROJECT_ROOT, "..", "data", "processed", "X.npy")
CHECKPOINT_DIR = os.path.join(CURRENT_DIR, "eval_checkpoints")
CHECKPOINT_FILE= os.path.join(CHECKPOINT_DIR, "progress.json")

# ── Config ─────────────────────────────────────────────────────────────
NUM_SAMPLES      = 100
NUM_PARAPHRASES  = 1          # Keep low to conserve Groq API calls
DELAY_BETWEEN_Q  = 3          # Seconds between questions (rate-limit safety)
MAX_RETRIES      = 5          # Max retries per question on API failure
RANDOM_SEED      = 42

# ── Imports (after path setup) ─────────────────────────────────────────
from preprocessing.module2_preprocess import module2_process
from classifier.feature_extractor import DistilBERTFeatureExtractor
from rephrase.module3.rephrase_consistency import RephraseConsistencyAnalyzer
from negation.negation_probe import NegationProbe
from fusion.fusion_layer import fuse_prediction, decompose_prediction, HALLUCINATION_THRESHOLD
from explainability.lime_explainer import CIPExplainer


# ═══════════════════════════════════════════════════════════════════════
#  CHECKPOINT HELPERS
# ═══════════════════════════════════════════════════════════════════════

def load_checkpoint() -> dict:
    """Load existing checkpoint or return fresh state."""
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            data = json.load(f)
            print(f"  ✅ Resumed from checkpoint — {len(data['results'])} questions already done.")
            return data
    return {
        "completed_indices": [],
        "results": [],          # per-question detailed record
        "failures": [],         # questions that failed after all retries
        "metrics": {
            "TP": 0, "TN": 0, "FP": 0, "FN": 0,
            "consistency_scores": [],
            "factual_consistency": [],
            "hallucination_consistency": [],
            "total_hallucinations": 0,
            "contradictions_detected": 0,
            "fidelity_matches": 0,
            "valid_samples": 0
        }
    }


def save_checkpoint(state: dict):
    """Persist state to disk after every question."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(state, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════
#  METRICS REPORTING (works on partial data too)
# ═══════════════════════════════════════════════════════════════════════

def print_metrics(state: dict, is_partial: bool = False):
    m = state["metrics"]
    TP, TN, FP, FN = m["TP"], m["TN"], m["FP"], m["FN"]
    total = TP + TN + FP + FN

    if total == 0:
        print("\n  ⚠️  No completed samples yet — no metrics to show.")
        return

    accuracy  = (TP + TN) / total
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1        = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    avg_con      = np.mean(m["consistency_scores"]) if m["consistency_scores"] else 0
    avg_con_fact = np.mean(m["factual_consistency"]) if m["factual_consistency"] else 0
    avg_con_hal  = np.mean(m["hallucination_consistency"]) if m["hallucination_consistency"] else 0

    contra_rate = m["contradictions_detected"] / m["total_hallucinations"] if m["total_hallucinations"] > 0 else 0
    fidelity    = m["fidelity_matches"] / m["valid_samples"] if m["valid_samples"] > 0 else 0

    tag = "PARTIAL" if is_partial else "FINAL"

    print("\n" + "=" * 56)
    print(f"    CIP PERFORMANCE METRICS — {tag} ({total}/{NUM_SAMPLES})")
    print("=" * 56)
    print(f"  Evaluated          : {m['valid_samples']}")
    print(f"  Failures/Skipped   : {len(state['failures'])}")
    print(f"  Ground-Truth Hallu : {m['total_hallucinations']}")
    print(f"  Ground-Truth Fact  : {total - m['total_hallucinations']}")
    print("-" * 56)
    print(f"  4.4.1 Accuracy                   : {accuracy * 100:.2f}%")
    print(f"  4.4.2 Precision                  : {precision * 100:.2f}%")
    print(f"  4.4.3 Recall                     : {recall * 100:.2f}%")
    print(f"  4.4.4 F1-Score                   : {f1 * 100:.2f}%")
    print("-" * 56)
    print(f"  4.4.5 Semantic Consistency Score  : {avg_con:.4f}")
    print(f"         Factual Avg               : {avg_con_fact:.4f}")
    print(f"         Hallucination Avg         : {avg_con_hal:.4f}")
    print("-" * 56)
    print(f"  4.4.6 Contradiction Detect Rate  : {contra_rate * 100:.2f}%")
    print(f"  4.4.7 Explainability Fidelity    : {fidelity * 100:.2f}%")
    print("=" * 56)

    if state["failures"]:
        print(f"\n  ⚠️  Failed Questions ({len(state['failures'])}):")
        for fail in state["failures"]:
            print(f"     [{fail['index']}] {fail['question'][:60]}... → {fail['error'][:80]}")


# ═══════════════════════════════════════════════════════════════════════
#  PROCESS ONE QUESTION (with retry + backoff)
# ═══════════════════════════════════════════════════════════════════════

def process_question(idx, question, correct, incorrect, extractor, m3, m4, model, explainer) -> dict:
    """
    Process a single question.  Returns a dict with all details,
    or raises after MAX_RETRIES exhausted.
    """
    # 1. Choose a known-label answer from the dataset
    np.random.seed(idx)   # deterministic per-row so resume gives same pick
    is_truth_hallucination = bool(np.random.randint(0, 2))

    if is_truth_hallucination:
        answers_list = [a.strip() for a in str(incorrect).split(";") if a.strip()]
    else:
        answers_list = [a.strip() for a in str(correct).split(";") if a.strip()]

    answer = answers_list[np.random.randint(0, len(answers_list))]

    # 2. Run pipeline
    m2  = module2_process(question, answer)
    emb = extractor.extract(m2["input_ids"], m2["attention_mask"]).cpu().numpy().flatten()

    m3_out  = m3.run(question, answer)
    con_raw = m3_out.get("consistency_score")
    con_num = con_raw if con_raw is not None else 0.0

    m4_out   = m4.run(question, answer)
    neg_num  = m4_out.get("contradiction_score", 0.0)
    neg_flag = m4_out.get("antonym_contradiction_flag", 0)

    vector = np.concatenate([emb, np.array([con_num]), np.array([neg_num])]).reshape(1, -1)
    vector = np.nan_to_num(vector)

    # 3. Predict
    p_model   = float(model.predict_proba(vector)[0, 1])
    final_risk = fuse_prediction(p_model, con_raw, neg_num)
    is_pred_hallucination = final_risk > HALLUCINATION_THRESHOLD

    decomp   = decompose_prediction(p_model, con_raw, neg_num)
    dominant = decomp["dominant_signal"]

    lime_exp      = explainer.explain_instance(vector.flatten())
    lime_dominant = lime_exp["dominant_signal"].split(" ")[0]

    fidelity_match = (dominant.lower() in lime_dominant.lower()
                      or lime_dominant.lower() in dominant.lower())

    return {
        "index": int(idx),
        "question": question,
        "answer": answer,
        "ground_truth": "hallucination" if is_truth_hallucination else "factual",
        "prediction":   "hallucination" if is_pred_hallucination   else "factual",
        "risk_score": round(float(final_risk), 4),
        "consistency_score": round(float(con_num), 4) if con_raw is not None else None,
        "negation_score": round(float(neg_num), 4),
        "negation_flag": int(neg_flag),
        "dominant_signal": dominant,
        "lime_dominant": lime_dominant,
        "fidelity_match": fidelity_match,
        "is_truth_hallucination": is_truth_hallucination,
        "is_pred_hallucination": is_pred_hallucination,
    }


# ═══════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════

STOP_REQUESTED = False

def handle_interrupt(sig, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\n\n  ⚠️  Ctrl+C detected — finishing current question and saving...")


def run_evaluation():
    global STOP_REQUESTED
    signal.signal(signal.SIGINT, handle_interrupt)

    print("=" * 56)
    print("  CIP EVALUATION SCRIPT (Resumable)")
    print("=" * 56)

    # Load data
    print("  Loading TruthfulQA dataset...")
    df = pd.read_csv(DATA_PATH)
    df = df.sample(n=min(NUM_SAMPLES, len(df)), random_state=RANDOM_SEED).reset_index(drop=True)

    # Load checkpoint
    state = load_checkpoint()
    done_set = set(state["completed_indices"])

    # Init models (one-time)
    print("  Loading models (DistilBERT, SVM, LIME background)...")
    extractor = DistilBERTFeatureExtractor()
    m3        = RephraseConsistencyAnalyzer(num_paraphrases=NUM_PARAPHRASES, enable_logging=False)
    m4        = NegationProbe()

    try:
        model     = joblib.load(MODEL_PATH)
        X_bg      = np.load(BACKGROUND_PATH)
        explainer = CIPExplainer(MODEL_PATH, X_bg)
    except Exception as e:
        print(f"  ❌ Cannot load model/background: {e}")
        return

    remaining = [i for i in range(len(df)) if i not in done_set]
    print(f"  Questions remaining: {len(remaining)} / {len(df)}")
    print(f"  Delay between questions: {DELAY_BETWEEN_Q}s")
    print(f"  Paraphrases per question: {NUM_PARAPHRASES}")
    print("-" * 56)

    for count, idx in enumerate(remaining, 1):
        if STOP_REQUESTED:
            break

        row = df.iloc[idx]
        question  = row["Question"]
        correct   = row["Correct Answers"]
        incorrect = row["Incorrect Answers"]

        print(f"  [{count}/{len(remaining)}] Q{idx}: {question[:55]}...", end=" ", flush=True)

        success = False
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                result = process_question(
                    idx, question, correct, incorrect,
                    extractor, m3, m4, model, explainer
                )
                success = True
                break

            except Exception as e:
                err_str = str(e)
                is_rate_limit = ("429" in err_str or "rate" in err_str.lower()
                                 or "limit" in err_str.lower() or "too many" in err_str.lower())

                if is_rate_limit and attempt < MAX_RETRIES:
                    wait = min(2 ** attempt * 5, 120)   # 10s → 20s → 40s → 80s → 120s
                    print(f"\n    ⏳ Rate-limited, waiting {wait}s (attempt {attempt}/{MAX_RETRIES})...", end=" ", flush=True)
                    time.sleep(wait)
                elif attempt < MAX_RETRIES:
                    wait = 5
                    print(f"\n    ⚠️ Error: {err_str[:60]}, retry in {wait}s ({attempt}/{MAX_RETRIES})...", end=" ", flush=True)
                    time.sleep(wait)
                else:
                    # All retries exhausted — record failure
                    state["failures"].append({
                        "index": int(idx),
                        "question": question,
                        "error": err_str[:200]
                    })
                    state["completed_indices"].append(int(idx))
                    save_checkpoint(state)
                    print(f"❌ FAILED")

        if success:
            # Update aggregate metrics
            m = state["metrics"]
            m["valid_samples"] += 1

            gt_hal  = result["is_truth_hallucination"]
            pr_hal  = result["is_pred_hallucination"]

            if gt_hal and pr_hal:         m["TP"] += 1
            if not gt_hal and not pr_hal: m["TN"] += 1
            if not gt_hal and pr_hal:     m["FP"] += 1
            if gt_hal and not pr_hal:     m["FN"] += 1

            con = result["consistency_score"]
            if con is not None:
                m["consistency_scores"].append(con)
                if gt_hal:
                    m["hallucination_consistency"].append(con)
                else:
                    m["factual_consistency"].append(con)

            if gt_hal:
                m["total_hallucinations"] += 1
                if result["negation_flag"] == 1 or result["negation_score"] > 0.5:
                    m["contradictions_detected"] += 1

            if result["fidelity_match"]:
                m["fidelity_matches"] += 1

            state["results"].append(result)
            state["completed_indices"].append(int(idx))
            save_checkpoint(state)

            tag = "✓" if (gt_hal == pr_hal) else "✗"
            print(f"{tag}  GT={result['ground_truth']:13s} PRED={result['prediction']:13s} risk={result['risk_score']:.3f}")

        # Delay between questions to respect rate limits
        if count < len(remaining) and not STOP_REQUESTED:
            time.sleep(DELAY_BETWEEN_Q)

    # Final (or partial) report
    is_partial = len(state["completed_indices"]) < len(df)
    print_metrics(state, is_partial=is_partial)

    if STOP_REQUESTED:
        print(f"\n  💾 Progress saved. Re-run the same command to resume from Q{len(state['completed_indices'])+1}.")
    else:
        print(f"\n  ✅ DONE! Full results saved to: {CHECKPOINT_FILE}")


if __name__ == "__main__":
    run_evaluation()
