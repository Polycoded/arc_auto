def hybrid_recommendation(
    ml_scores: dict,
    rule_scores: dict,
    ml_weight: float,
    rule_weight: float,
    meta_features: dict
) -> list:
  """
  Combine ML predictions with rule-based scores and return top-3 algorithms.
  """

  max_rule = max(rule_scores.values()) if rule_scores else 1.0
  rule_scores_norm = {
    algo: (score / max_rule) if max_rule > 0 else 0.0
    for algo, score in rule_scores.items()
  }

  hybrid_scores = {}
  all_algos = set(ml_scores.keys()) | set(rule_scores.keys())

  for algo in all_algos:
    ml_score = ml_scores.get(algo, 0.0)
    rs = rule_scores_norm.get(algo, 0.0)
    hybrid_scores[algo] = ml_weight * ml_score + rule_weight * rs

  ranked = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)

  recs = []
  for rank, (algo, hscore) in enumerate(ranked[:3], 1):
    ml_score = ml_scores.get(algo, 0.0)
    rs = rule_scores_norm.get(algo, 0.0)
    agreement = 1 - abs(ml_score - rs)
    confidence = min(hscore * (1 + 0.3 * agreement), 1.0)
    explanation = generate_explanation(algo, meta_features, ml_score, rs)
    recs.append({
      "rank": rank,
      "algorithm": algo,
      "confidence": round(confidence * 100, 1),
      "hybrid_score": round(hscore, 3),
      "ml_contribution": round(ml_score * ml_weight, 3),
      "rule_contribution": round(rs * rule_weight, 3),
      "explanation": explanation
    })

  return recs

def generate_explanation(algorithm, meta_features, ml_score, rule_score):
  autocorr = meta_features.get("value__autocorrelation__lag_1", 0.0)
  trend = meta_features.get("value__linear_trend__slope", 0.0)
  entropy = meta_features.get("value__fft_aggregated__spectral_entropy", 0.0)
  length = meta_features.get("value__length", 0.0)

  parts = []

  if algorithm in ["XGBoost", "LightGBM"]:
    if autocorr > 0.7:
      parts.append(f"Strong autocorrelation ({autocorr:.2f}) → tree models work well")
    if entropy > 2.0:
      parts.append(f"High spectral complexity (entropy={entropy:.2f})")

  if algorithm in ["Ridge", "Lasso"]:
    if abs(trend) > 0.05:
      parts.append(f"Clear linear trend (slope={trend:.3f})")
    if length < 500:
      parts.append(f"Small dataset ({int(length)} points) → simpler models preferred")

  parts.append(f"ML confidence={ml_score:.1%}, rule support={rule_score:.1%}")
  return " | ".join(parts) if parts else "General suitability based on dataset characteristics"
