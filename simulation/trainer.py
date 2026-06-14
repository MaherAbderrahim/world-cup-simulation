"""
trainer.py - Apprentissage des forces d'attaque et defense par equipe.
Modele : home_goals ~ Poisson(att_home * def_away), away_goals ~ Poisson(att_away * def_home).
Pas de home advantage (comme specifie).
Maximisation de la log-vraisemblance ponderee par final_weight.
Post-traitement : shrinkage bayesien vers 1.0 (decay).
"""

import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _neg_loglik(params, teams_idx, home_idx, away_idx, hg, ag, w, league_avg):
    n = len(teams_idx)
    log_att = params[:n]
    log_def = params[n:]
    att = np.exp(log_att)
    defn = np.exp(log_def)
    a_h = att[home_idx]
    d_a = defn[away_idx]
    a_a = att[away_idx]
    d_h = defn[home_idx]
    lam_h = a_h * d_a * league_avg
    lam_a = a_a * d_h * league_avg
    ll = w * (hg * np.log(lam_h + 1e-9) - lam_h + ag * np.log(lam_a + 1e-9) - lam_a)
    return -ll.sum()


def _team_match_counts(df, team_list):
    counts = {t: 0 for t in team_list}
    for t in df["home_team"]:
        if t in counts:
            counts[t] += 1
    for t in df["away_team"]:
        if t in counts:
            counts[t] += 1
    return counts


def fit_strengths(
    matches_df: pd.DataFrame,
    decay_attack: float = 0.05,
    decay_defense: float = 0.05,
    league_avg_goals: float = 1.35,
) -> pd.DataFrame:
    """Retourne un DataFrame team/attack/defense/n_matches pour toutes les equipes du dataset."""
    df = matches_df.copy()
    df = df.dropna(subset=["home_team", "away_team", "home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["final_weight"] = pd.to_numeric(df["final_weight"], errors="coerce").fillna(1.0)

    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    home_idx = df["home_team"].map(team_to_idx).values
    away_idx = df["away_team"].map(team_to_idx).values
    hg = df["home_score"].values
    ag = df["away_score"].values
    w = df["final_weight"].values

    # initialisation log(1) = 0
    x0 = np.zeros(2 * n)
    res = minimize(
        _neg_loglik,
        x0,
        args=(np.arange(n), home_idx, away_idx, hg, ag, w, league_avg_goals),
        method="L-BFGS-B",
        options={"maxiter": 300, "ftol": 1e-6},
    )
    log_att = res.x[:n]
    log_def = res.x[n:]
    att = np.exp(log_att)
    defn = np.exp(log_def)

    # shrinkage bayesien
    att = att * (1 - decay_attack) + 1.0 * decay_attack
    defn = defn * (1 - decay_defense) + 1.0 * decay_defense

    counts = _team_match_counts(df, teams)
    out = pd.DataFrame({
        "team": teams,
        "attack": att,
        "defense": defn,
        "n_matches": [counts[t] for t in teams],
    })
    # Indicateur de force composite
    out["strength"] = (out["attack"] / out["defense"]).round(3)
    out = out.sort_values("strength", ascending=False).reset_index(drop=True)
    return out


def save_strengths(strengths: pd.DataFrame, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    strengths.to_csv(out_path, index=False)


def load_strengths(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Force numerique
    for c in ("attack", "defense", "strength"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(1.0)
    return df


if __name__ == "__main__":
    import yaml

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = yaml.safe_load(open(os.path.join(here, "config.yaml")))
    df = pd.read_csv(os.path.join(here, "data", "matches_weighted.csv"))
    s = fit_strengths(
        df,
        decay_attack=cfg.get("ATTACK_DECAY", 0.05),
        decay_defense=cfg.get("DEFENSE_DECAY", 0.05),
        league_avg_goals=cfg.get("LEAGUE_AVG_GOALS", 1.35),
    )
    out = os.path.join(here, "outputs", "csv", "team_strength.csv")
    save_strengths(s, out)
    print(f"[trainer] Strengths saved -> {out}")
    print(s.head(15).to_string(index=False))
