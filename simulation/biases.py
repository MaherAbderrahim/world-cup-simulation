"""
biases.py - Application des biais systeme + focus team sur les forces entraines.

Regles :
- TEAM_BIASES (locked) : multipliers statiques par equipe, definis dans config.yaml
- FOCUS_TEAM_MODE (UI) : override optionnel du bias pour UNE equipe
- Formules : attack_final = attack_base * exp(+0.5 * ln(bias))
             defense_final = defense_base * exp(-0.5 * ln(bias))
  (symetrie geometrique : produit att*def reste inchange, mais le ratio att/def
   est modifie -> la force relative de l'equipe bouge reellement)
- Equipe absente du mapping -> bias = 1.0 (no-op)
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _build_bias_map(cfg: dict) -> dict:
    """Construit le dict {team: bias} a partir de la config."""
    tb = cfg.get("TEAM_BIASES", {}) or {}
    bias_map = {}
    for team, val in (tb.get("DOWN_ADJUST") or {}).items():
        try:
            bias_map[team] = float(val)
        except (TypeError, ValueError):
            continue
    for team, val in (tb.get("UP_ADJUST") or {}).items():
        try:
            bias_map[team] = float(val)
        except (TypeError, ValueError):
            continue
    # focus team override
    f = cfg.get("FOCUS_TEAM_MODE", {}) or {}
    if f.get("enabled") and f.get("team"):
        try:
            bias_map[f["team"]] = float(f.get("bias_override", 1.05))
        except (TypeError, ValueError):
            pass
    return bias_map


def get_bias_map(cfg: dict) -> dict:
    return _build_bias_map(cfg)


def apply_biases(strengths: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Applique les biais au DataFrame strengths.
    Renvoie (df_modifie, bias_map_utilise).

    Note technique : on applique sqrt(bias) sur l'attaque et 1/sqrt(bias) sur
    la defense (en log). Cela preserve le produit att*def (donc les lambdas
    Poisson moyen restent stables) MAIS modifie le ratio att/def -> la
    force relative de l'equipe dans le match-play change reellement.
    """
    bias_map = _build_bias_map(cfg)
    df = strengths.copy()
    df["bias"] = df["team"].map(lambda t: bias_map.get(t, 1.0))
    log_bias = np.log(df["bias"].clip(lower=1e-6))
    df["attack"] = df["attack"] * np.exp(0.5 * log_bias)
    df["defense"] = df["defense"] * np.exp(-0.5 * log_bias)
    df["strength"] = (df["attack"] / df["defense"]).round(4)
    return df, bias_map
