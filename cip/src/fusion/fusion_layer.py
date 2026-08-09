# cip/src/fusion/fusion_layer.py

"""
Adaptive Fusion Layer
=====================
Dynamically adjusts signal weights based on signal confidence/reliability
instead of using fixed weights. This produces more accurate predictions
because the system emphasizes whichever signal is most informative for
each specific query.

Signals:
  • p_model       — Embedding model probability (from classifier)
  • consistency   — Rephrase consistency score (Module 3)
  • negation      — Negation contradiction score (Module 4)

None-safety:
  When a signal is None (module failed / not applicable), its weight is
  set to 0.0 so it is excluded from the fusion.  The remaining weights
  are re-normalised to sum to 1.0.
"""

# -------------------------------------------------
# Base weights (prior/default)
# -------------------------------------------------
BASE_ALPHA = 0.20   # embedding  (reduced — less reliance on semantic model)
BASE_BETA  = 0.60   # consistency (boosted — strongest hallucination indicator)
BASE_GAMMA = 0.20   # negation

# -------------------------------------------------
# Hallucination threshold
# -------------------------------------------------
HALLUCINATION_THRESHOLD = 0.50   # risk > 0.50 → Hallucination


def _compute_adaptive_weights(
    p_model: float,
    consistency_score: float | None,
    negation_score: float | None,
) -> tuple[float, float, float]:
    """
    Dynamically adjust weights based on signal confidence.

    If a signal is None (module failed), its weight is zeroed out
    so it cannot contribute to the final risk score.  The remaining
    weights are normalised to sum to 1.0.
    """
    alpha = BASE_ALPHA
    beta  = BASE_BETA  if consistency_score is not None else 0.0
    gamma = BASE_GAMMA if negation_score    is not None else 0.0

    # ── Embedding confidence boost ──
    model_confidence = abs(p_model - 0.5) * 2  # 0.0 = uncertain, 1.0 = certain
    alpha += 0.15 * model_confidence

    # ── Consistency boost (only when score is available) ──
    if consistency_score is not None:
        if consistency_score < 0.3:
            beta += 0.20  # strong signal — heavily boost
        elif consistency_score < 0.5:
            beta += 0.10  # moderate signal

    # ── Negation boost (only when score is available) ──
    if negation_score is not None:
        if negation_score > 0.6:
            gamma += 0.20  # strong contradiction detected
        elif negation_score > 0.4:
            gamma += 0.10

    # ── Normalize so weights sum to 1.0 ──
    total = alpha + beta + gamma
    if total > 0:
        alpha /= total
        beta  /= total
        gamma /= total
    else:
        # Fallback: only embedding is always available
        alpha = 1.0
        beta  = 0.0
        gamma = 0.0

    return alpha, beta, gamma


def fuse_prediction(
    p_model: float,
    consistency_score: float | None,
    negation_score: float | None,
) -> float:
    """
    Weighted fusion of three signals with adaptive weights.

    Returns a float in [0, 1] representing hallucination risk.
    Higher = more likely hallucination.

    None signals are excluded (weight = 0).
    """

    # Compute adaptive weights (handles None internally)
    alpha, beta, gamma = _compute_adaptive_weights(
        p_model, consistency_score, negation_score
    )

    # Use 0.0 for arithmetic only — weight is already 0 so product is 0
    _consistency = consistency_score if consistency_score is not None else 0.0
    _negation    = negation_score    if negation_score    is not None else 0.0

    final_score = (
        alpha * p_model
        + beta * (1 - _consistency)    # invert: low consistency → high risk
        + gamma * _negation
    )

    return float(final_score)


def decompose_prediction(
    p_model: float,
    consistency_score: float | None,
    negation_score: float | None,
) -> dict:
    """
    Direct Decomposition — exact contribution of each signal.

    Returns a breakdown showing:
      • Each signal's weight, raw contribution, and percentage of risk
      • The dominant signal
      • The adaptive weights used
    """

    alpha, beta, gamma = _compute_adaptive_weights(
        p_model, consistency_score, negation_score
    )

    _consistency = consistency_score if consistency_score is not None else 0.0
    _negation    = negation_score    if negation_score    is not None else 0.0

    emb_contrib = alpha * p_model
    con_contrib = beta * (1 - _consistency)
    neg_contrib = gamma * _negation
    total = emb_contrib + con_contrib + neg_contrib

    # Percentage of total risk attributed to each signal
    if total > 0:
        emb_pct = emb_contrib / total * 100
        con_pct = con_contrib / total * 100
        neg_pct = neg_contrib / total * 100
    else:
        emb_pct = con_pct = neg_pct = 33.3

    contributions = {
        "Embedding": abs(emb_contrib),
        "Consistency": abs(con_contrib),
        "Negation": abs(neg_contrib),
    }
    dominant = max(contributions, key=contributions.get)

    return {
        "final_risk": float(total),
        "embedding": {
            "weight": round(alpha, 3),
            "contribution": round(emb_contrib, 4),
            "percentage": round(emb_pct, 1),
        },
        "consistency": {
            "weight": round(beta, 3),
            "contribution": round(con_contrib, 4),
            "percentage": round(con_pct, 1),
            "available": consistency_score is not None,
        },
        "negation": {
            "weight": round(gamma, 3),
            "contribution": round(neg_contrib, 4),
            "percentage": round(neg_pct, 1),
            "available": negation_score is not None,
        },
        "dominant_signal": dominant,
        "weights_used": {
            "alpha": round(alpha, 3),
            "beta": round(beta, 3),
            "gamma": round(gamma, 3),
        },
    }