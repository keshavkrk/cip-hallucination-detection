import sys
import os

# -------------------------------------------------
# FIX PYTHON PATH
# -------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

# -------------------------------------------------
# Imports
# -------------------------------------------------

import numpy as np
import joblib

from llm_interface.real_llm import llm_answer
from preprocessing.module2_preprocess import module2_process
from classifier.feature_extractor import DistilBERTFeatureExtractor
from rephrase.module3.rephrase_consistency import RephraseConsistencyAnalyzer
from negation.negation_probe import NegationProbe
from fusion.fusion_layer import fuse_prediction

DATA_DIR = os.path.join(os.path.dirname(PROJECT_ROOT), "data", "processed")
MODEL_PATH = os.path.join(DATA_DIR, "hallucination_model.pkl")
_model = None


def _get_model():
    """Lazy-load model; returns None if file missing."""
    global _model
    if _model is not None:
        return _model
    if os.path.isfile(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)
        return _model
    return None


extractor = DistilBERTFeatureExtractor()
m3 = RephraseConsistencyAnalyzer(num_paraphrases=3)
m4 = NegationProbe()


def _build_classifier_input(
    model,
    embedding: np.ndarray,
    consistency: float,
    negation: float,
) -> np.ndarray:
    """Build a classifier input vector that matches the loaded model."""

    expected_features = getattr(model, "n_features_in_", embedding.shape[0])

    if expected_features == embedding.shape[0]:
        return embedding.reshape(1, -1)

    if expected_features == embedding.shape[0] + 2:
        print("│  ⚠️  Legacy 770-d model detected; using compatibility input     │")
        return np.concatenate([
            embedding,
            np.array([consistency]),
            np.array([negation])
        ]).reshape(1, -1)

    raise ValueError(
        f"Loaded model expects {expected_features} features, but the pipeline can provide 768 or 770."
    )


def run_cip_pipeline(question: str) -> dict:

    print("\n" + "=" * 70)
    print("              CIP HALLUCINATION DETECTION PIPELINE")
    print("=" * 70)
    print(f"  Input Question: {question}")
    print("=" * 70)

    # Step 1: LLM answer
    answer = llm_answer(question)

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│  TEXT PREPROCESSING                                           │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Question (clean) : {question[:55]}")
    print(f"│  LLM Answer       : {answer[:55]}{'…' if len(answer) > 55 else ''}")

    # Step 2: Embedding
    m2 = module2_process(question, answer)

    embedding = extractor.extract(
        m2["input_ids"],
        m2["attention_mask"]
    ).cpu().numpy().flatten()

    print(f"│  QA Text           : {m2['qa_text'][:55]}{'…' if len(m2['qa_text']) > 55 else ''}")
    print(f"│  Input IDs shape   : {m2['input_ids'].shape}")
    print(f"│  Attention mask    : {m2['attention_mask'].shape}")
    print("└─────────────────────────────────────────────────────────────────┘")

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│  TRANSFORMER FEATURE EXTRACTION (DistilBERT)                  │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Embedding shape   : ({len(embedding)},)")
    print(f"│  Embedding [0:5]   : {[round(float(x), 4) for x in embedding[:5]]}")
    print(f"│  Embedding norm    : {float(np.linalg.norm(embedding)):.4f}")
    print("└─────────────────────────────────────────────────────────────────┘")

    # Step 3: Load model before building the classifier input
    model = _get_model()

    # Step 4: Consistency
    m3_out = m3.run(question, answer)

    consistency = m3_out.get("consistency_score") or 0.0
    paraphrases = m3_out.get("paraphrases", [])
    rephrased_answers = m3_out.get("rephrased_answers", [])

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│  REPHRASE CONSISTENCY ANALYZER                                │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Consistency Score : {consistency:.4f}")
    print(f"│  Paraphrases ({len(paraphrases)})  :")
    for i, p in enumerate(paraphrases, 1):
        print(f"│    {i}. {p[:58]}{'…' if len(p) > 58 else ''}")
    print(f"│  Rephrased Answers ({len(rephrased_answers)}):")
    for i, a in enumerate(rephrased_answers, 1):
        print(f"│    {i}. {a[:58]}{'…' if len(a) > 58 else ''}")
    if m3_out.get("reason"):
        print(f"│  Reason            : {m3_out['reason']}")
    print("└─────────────────────────────────────────────────────────────────┘")

    # Step 5: Negation
    m4_out = m4.run(question, answer)

    negation = m4_out.get("negation_score", m4_out.get("contradiction_score", 0.0))
    negated_question = m4_out.get("negated_question")
    negated_answer = m4_out.get("negated_answer")

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│  NEGATION PROBE                                               │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Contradiction Flag  : {m4_out.get('antonym_contradiction_flag', 0)}")
    print(f"│  Contradiction Score : {m4_out.get('contradiction_score', 0.0):.4f}")
    print(f"│  Negation Risk       : {negation:.4f}")
    if negated_question:
        print(f"│  Negated Question    : {negated_question[:55]}{'…' if len(negated_question) > 55 else ''}")
    if negated_answer:
        print(f"│  Negated Answer      : {negated_answer[:55]}{'…' if len(negated_answer) > 55 else ''}")
    if m4_out.get("reason"):
        print(f"│  Reason              : {m4_out['reason']}")
    print("└─────────────────────────────────────────────────────────────────┘")

    # Step 6: Feature vector for the classifier
    vector = _build_classifier_input(
        model=model,
        embedding=embedding,
        consistency=consistency,
        negation=negation,
    )

    vector = np.nan_to_num(vector)

    # Step 7: Model probability
    if model is not None:
        p_model = model.predict_proba(vector)[0, 1]
    else:
        p_model = 0.3  # lean factual when model not available (innocent until proven guilty)

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│  HALLUCINATION CLASSIFIER (Calibrated SVM)                    │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Model loaded       : {'✅ Yes' if model is not None else '❌ No (using default p=0.3)'}")
    print(f"│  P(hallucination)   : {p_model:.4f}")
    print(f"│  P(factual)         : {1 - p_model:.4f}")
    print("└─────────────────────────────────────────────────────────────────┘")

    # Step 8: Adaptive Fusion
    final_risk = fuse_prediction(
        p_model=p_model,
        consistency_score=consistency,
        negation_score=negation,
    )

    prediction = "Hallucination" if final_risk > 0.5 else "Factual"

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│  FEATURE FUSION LAYER                                         │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Final Fused Risk          : {final_risk:.4f}")
    print(f"│  Prediction                : {'🔴 ' + prediction if prediction == 'Hallucination' else '🟢 ' + prediction}")
    print("└─────────────────────────────────────────────────────────────────┘")

    print("\n" + "=" * 70)
    print(f"  FINAL RESULT: {prediction}  |  Risk: {final_risk:.4f}  |  Confidence: {1 - final_risk:.4f}")
    print("=" * 70 + "\n")

    return {
        "answer": answer,
        "p_model": float(p_model),
        "consistency": float(consistency),
        "negation": float(negation),
        "final_risk": float(final_risk),
        "prediction": prediction,
        "paraphrases": paraphrases,
        "rephrased_answers": rephrased_answers,
        "negated_question": negated_question,
        "negated_answer": negated_answer,
        "model_loaded": model is not None,
    }