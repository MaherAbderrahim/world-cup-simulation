"""
match_engine.py - Simulation d'un match et calcul des probabilites.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import poisson


def get_strengths(strengths_df: pd.DataFrame) -> dict:
    """Indexe les forces par team pour acces O(1)."""
    return strengths_df.set_index("team")[["attack", "defense"]].to_dict("index")


def expected_goals(att_a, def_b, league_avg):
    return att_a * def_b * league_avg, league_avg * league_avg  # placeholder, voir ci-dessous


def expected_goals_pair(att_a, def_b, att_b, def_a, league_avg):
    """Buts attendus : home_team = A, away_team = B (modele symetrique sans home adv)."""
    lam_a = att_a * def_b * league_avg
    lam_b = att_b * def_a * league_avg
    return lam_a, lam_b


def match_probabilities(lam_a, lam_b, max_goals=12):
    """P(home_win), P(draw), P(away_win) par double convolution Poisson."""
    p = np.zeros((max_goals + 1, max_goals + 1))
    pa = poisson.pmf(np.arange(max_goals + 1), lam_a)
    pb = poisson.pmf(np.arange(max_goals + 1), lam_b)
    for i in range(max_goals + 1):
        p[i, :] = pa[i] * pb
    p_home = np.tril(p, -1).sum()
    p_draw = np.trace(p)
    p_away = np.triu(p, 1).sum()
    return p_home, p_draw, p_away


def simulate_match(team_a, team_b, strengths: dict, league_avg: float,
                   rng: np.random.Generator, max_goals: int = 12,
                   stage: str = "group") -> dict:
    sa = strengths.get(team_a, {"attack": 1.0, "defense": 1.0})
    sb = strengths.get(team_b, {"attack": 1.0, "defense": 1.0})
    lam_a, lam_b = expected_goals_pair(sa["attack"], sb["defense"],
                                        sb["attack"], sa["defense"], league_avg)
    score_a = int(rng.poisson(lam_a))
    score_b = int(rng.poisson(lam_b))
    result = simulate_with_tiebreak if stage in ("R32", "R16", "QF", "SF", "F") else simulate_group

    if stage == "group":
        score_a, score_b = int(rng.poisson(lam_a)), int(rng.poisson(lam_b))
        winner = team_a if score_a > score_b else (team_b if score_b > score_a else "draw")
    else:
        score_a, score_b, winner = result(
            score_a, score_b, lam_a, lam_b, sa["attack"], sb["defense"],
            sa["defense"], sb["attack"], league_avg, rng
        )

    p_h, p_d, p_a = match_probabilities(lam_a, lam_b, max_goals=max_goals)
    return {
        "team_a": team_a,
        "team_b": team_b,
        "score_a": score_a,
        "score_b": score_b,
        "winner": winner,
        "lambda_a": float(lam_a),
        "lambda_b": float(lam_b),
        "p_home_win": float(p_h),
        "p_draw": float(p_d),
        "p_away_win": float(p_a),
        "stage": stage,
    }


def simulate_group(score_a, score_b, lam_a, lam_b, *args):
    # en groupe on regenere direct (le caller le fait deja, mais on garde la signature)
    return int(score_a), int(score_b), "draw" if score_a == score_b else (
        "home" if score_a > score_b else "away"
    )


def simulate_with_tiebreak(score_a, score_b, lam_a, lam_b,
                           att_a, def_b, att_b, def_a,
                           league_avg, rng, et_lambda=0.25,
                           pen_min=0.30, pen_max=0.70):
    """Prolongations Poisson(et_lambda) puis TAB si encore nul."""
    if score_a != score_b:
        return score_a, score_b, "home" if score_a > score_b else "away"
    et_a = int(rng.poisson(et_lambda))
    et_b = int(rng.poisson(et_lambda))
    score_a += et_a
    score_b += et_b
    if score_a != score_b:
        return score_a, score_b, "home" if score_a > score_b else "away"
    # TAB
    p_a = att_a * def_b / (att_a * def_b + att_b * def_a + 1e-9)
    p_a = max(pen_min, min(pen_max, p_a))
    if rng.random() < p_a:
        return score_a + 1, score_b, "home"
    return score_a, score_b + 1, "away"
