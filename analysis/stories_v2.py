"""
stories_v2.py - Extraction de recits exploitables pour contenu social.

Fonctionnalites :
- crazy_match_stories : vrais matchs (avec contexte) ayant des scores extremes
- tunisia_paths : chemins empruntes par la Tunisie dans les sims ou elle performe
- signature_upsets : matchs remportes avec < X% de chances
- tunisia_highlights : tout ce qui concerne la Tunisie (victoires, defaites, scores)
- save_rich_stories : export JSON + CSV
"""

from __future__ import annotations
import json
import os
import csv
from collections import Counter, defaultdict
import pandas as pd


def crazy_match_stories(finals, top_n=20, min_goals=5, max_per_sim=3):
    """Retourne les matchs les plus spectaculaires (score cumule >= min_goals).

    Dedup : on garde au plus max_per_sim matchs par simulation pour diversifier.
    Tri : par nombre de buts decroissant, puis par p_winner croissant.
    """
    stories = []
    seen_sig = Counter()
    for sim_idx, sim in enumerate(finals.get("all_brackets", [])):
        for stage, matches in sim["bracket"].items():
            for m in matches:
                total = m["score_a"] + m["score_b"]
                if total < min_goals:
                    continue
                sig = (m["team_a"], m["team_b"], m["score_a"], m["score_b"])
                if seen_sig[sig] >= 1:
                    continue
                seen_sig[sig] += 1
                p_winner = m["p_home_win"] if m["winner"] == "home" else m["p_away_win"]
                winner = m["team_a"] if m["winner"] == "home" else m["team_b"]
                stories.append({
                    "sim_id": sim_idx,
                    "stage": stage,
                    "team_a": m["team_a"],
                    "team_b": m["team_b"],
                    "score": f"{m['score_a']}-{m['score_b']}",
                    "score_a": m["score_a"],
                    "score_b": m["score_b"],
                    "winner": winner,
                    "p_winner": round(p_winner, 3),
                    "total_goals": total,
                })
    # Tri par spectaculaire : total_goals desc, puis p_winner asc (= plus d'upset)
    stories.sort(key=lambda x: (-x["total_goals"], x["p_winner"]))
    return stories[:top_n]


def signature_upsets(finals, threshold_p=0.20, top_n=15):
    """Matchs ou le winner avait < threshold_p de chances.

    Ce sont les 'vraies' upsets (ex: Maroc 1-0 Bresil avec p=0.12).
    """
    upsets = []
    for sim_idx, sim in enumerate(finals.get("all_brackets", [])):
        for stage, matches in sim["bracket"].items():
            for m in matches:
                if m["winner"] == "draw":
                    continue
                p_winner = m["p_home_win"] if m["winner"] == "home" else m["p_away_win"]
                if p_winner < threshold_p:
                    winner = m["team_a"] if m["winner"] == "home" else m["team_b"]
                    loser = m["team_b"] if m["winner"] == "home" else m["team_a"]
                    upsets.append({
                        "sim_id": sim_idx,
                        "stage": stage,
                        "winner": winner,
                        "loser": loser,
                        "score": f"{m['score_a']}-{m['score_b']}",
                        "p_winner": round(p_winner, 3),
                    })
    # Dedup par signature
    seen = set()
    unique = []
    for u in upsets:
        sig = (u["stage"], u["winner"], u["loser"], u["score"])
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(u)
    # Tri par p_winner asc (le plus improbable d'abord)
    unique.sort(key=lambda x: x["p_winner"])
    return unique[:top_n]


def tunisia_paths(finals, track_team="Tunisia", max_paths=10):
    """Chemins empruntes par la Tunisie dans les sims ou elle atteint au moins R32.

    Retourne pour chaque sim : le tour atteint, l'adversaire, le score, p_win.
    """
    paths = []
    for sim_idx, sim in enumerate(finals.get("all_brackets", [])):
        reached = None
        match_info = None
        # Cherche la derniere apparition de la Tunisie
        for stage in ["R32", "R16", "QF", "SF", "F"]:
            for m in sim["bracket"].get(stage, []):
                if track_team in (m["team_a"], m["team_b"]):
                    winner = m["team_a"] if m["winner"] == "home" else m["team_b"]
                    p_tun = m["p_home_win"] if m["team_a"] == track_team else m["p_away_win"]
                    opponent = m["team_b"] if m["team_a"] == track_team else m["team_a"]
                    tun_won = winner == track_team
                    if reached is None or stage == reached:
                        match_info = {
                            "sim_id": sim_idx,
                            "stage": stage,
                            "opponent": opponent,
                            "score": f"{m['score_a']}-{m['score_b']}",
                            "p_tunisia": round(p_tun, 3),
                            "tunisia_won": tun_won,
                        }
                        reached = stage
                        if not tun_won:
                            break
        if match_info:
            paths.append(match_info)
    return paths[:max_paths]


def tunisia_highlights(finals, track_team="Tunisia"):
    """Resume structure des resultats de la Tunisie a travers toutes les sims.

    - Victoires les plus improbables
    - Defaites les plus improbables (l'upset subi)
    - Scores typiques
    """
    wins = []
    losses = []
    score_counter = Counter()
    for sim_idx, sim in enumerate(finals.get("all_brackets", [])):
        for stage, matches in sim["bracket"].items():
            for m in matches:
                if track_team not in (m["team_a"], m["team_b"]):
                    continue
                is_home = m["team_a"] == track_team
                p_win = m["p_home_win"] if is_home else m["p_away_win"]
                won = (m["winner"] == "home" and is_home) or (m["winner"] == "away" and not is_home)
                opponent = m["team_b"] if is_home else m["team_a"]
                rec = {
                    "sim_id": sim_idx,
                    "stage": stage,
                    "opponent": opponent,
                    "score": f"{m['score_a']}-{m['score_b']}",
                    "p_tunisia": round(p_win, 3),
                }
                if won:
                    wins.append(rec)
                else:
                    losses.append(rec)
                score_counter[f"{m['score_a']}-{m['score_b']}"] += 1
    wins.sort(key=lambda x: x["p_tunisia"])  # plus improbable en premier
    losses.sort(key=lambda x: -x["p_tunisia"])  # plus improbable (l'upset subi) en premier
    return {
        "tunisia_wins": {
            "total": len(wins),
            "most_improbable": wins[:5],
        },
        "tunisia_losses": {
            "total": len(losses),
            "most_improbable": losses[:5],
        },
        "common_scores": score_counter.most_common(10),
    }


def save_rich_stories(finals, out_dir, track_team="Tunisia"):
    """Sauvegarde tous les recits en JSON + un CSV exploitable."""
    os.makedirs(out_dir, exist_ok=True)

    crazy = crazy_match_stories(finals, top_n=30, min_goals=5)
    upsets = signature_upsets(finals, threshold_p=0.20, top_n=20)
    tun_paths = tunisia_paths(finals, track_team, max_paths=15)
    tun_hl = tunisia_highlights(finals, track_team)

    # JSON
    with open(os.path.join(out_dir, "crazy_match_stories.json"), "w", encoding="utf-8") as f:
        json.dump(crazy, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "signature_upsets.json"), "w", encoding="utf-8") as f:
        json.dump(upsets, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{track_team.lower()}_paths.json"), "w", encoding="utf-8") as f:
        json.dump(tun_paths, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{track_team.lower()}_highlights.json"), "w", encoding="utf-8") as f:
        json.dump(tun_hl, f, indent=2, ensure_ascii=False)

    # CSV exploitable : les crazy matches
    if crazy:
        df = pd.DataFrame(crazy)
        df.to_csv(os.path.join(out_dir, "crazy_match_stories.csv"), index=False, encoding="utf-8")
    if upsets:
        df = pd.DataFrame(upsets)
        df.to_csv(os.path.join(out_dir, "signature_upsets.csv"), index=False, encoding="utf-8")

    return {
        "n_crazy": len(crazy),
        "n_upsets": len(upsets),
        "n_tunisia_paths": len(tun_paths),
        "tunisia_wins": tun_hl["tunisia_wins"]["total"],
        "tunisia_losses": tun_hl["tunisia_losses"]["total"],
    }
