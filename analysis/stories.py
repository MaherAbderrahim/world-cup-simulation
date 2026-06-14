"""
stories.py - Extraction automatique de narratives (compatible avec le nouveau simulator).
"""

from __future__ import annotations
import json
import os
from collections import Counter


def tunisia_title_paths(finals, track_team="Tunisia"):
    """Pas applicable directement : on regarde le nb de sims ou la team a le titre."""
    champ_probs = finals.get("champion_probs", {})
    n = finals.get("n_sims", 0)
    count = int(champ_probs.get(track_team, 0) * n)
    # Renvoie une liste vide (les details ne sont plus stockes)
    return [{"team": track_team, "scenario": f"~{count} simulations avec titre"} for _ in range(min(count, 20))]


def crazy_matches(finals, min_goals=6):
    """Les details par match ne sont plus stockes par defaut. On renvoie les distributions
    de scores par stage les plus probables au-dessus du seuil."""
    out = []
    for key, dist in finals.get("match_score_dist", {}).items():
        for sa_sb, c in dist.items():
            try:
                sa, sb = map(int, sa_sb.split("-"))
            except ValueError:
                continue
            if sa + sb >= min_goals:
                out.append({"stage_slot": key, "score": sa_sb, "count": c})
    out.sort(key=lambda x: -x["count"])
    return out[:50]


def summary_dict(finals):
    n = finals.get("n_sims", 0)
    return {
        "n_sims": n,
        "elapsed_sec": round(finals.get("elapsed_sec", 0), 2),
        "top_champions": sorted(finals.get("champion_probs", {}).items(),
                                key=lambda x: -x[1])[:10],
        "top_runners_up": sorted(finals.get("runner_up_probs", {}).items(),
                                 key=lambda x: -x[1])[:5],
        "tunisia_summary": finals.get("tunisia_summary", {}),
        "qualification_top10": sorted(finals.get("qualification_probs", {}).items(),
                                      key=lambda x: -x[1])[:10],
        "chaos_score": finals.get("chaos_score", 0),
    }


def save_stories(finals, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summary = summary_dict(finals)
    with open(os.path.join(out_dir, "stories_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    crazy = crazy_matches(finals, min_goals=6)
    with open(os.path.join(out_dir, "crazy_matches.json"), "w", encoding="utf-8") as f:
        json.dump(crazy[:50], f, indent=2, ensure_ascii=False)
    return summary
