"""
tournament_engine.py - Simulation complete d'une Coupe du Monde 2026.
48 equipes, 12 groupes de 4, top 2 + 8 meilleurs 3e en R32, puis R16, QF, SF, F.
"""

from __future__ import annotations
from itertools import combinations
from collections import defaultdict
import numpy as np

from data.qualified_teams_2026 import WC_2026_GROUPS
from simulation.match_engine import simulate_match


STAGE_ORDER = ["R32", "R16", "QF", "SF", "F"]


def play_group_stage(groups, strengths, league_avg, rng, sim_match=simulate_match):
    """Joue les 6 matchs de chaque groupe (round-robin 4 equipes).
    Retourne standings par groupe, et le tableau des 3e classes.
    """
    group_results = {}
    third_place = []
    for letter, teams in groups.items():
        standings = {t: {"pts": 0, "gf": 0, "ga": 0, "w": 0, "d": 0, "l": 0} for t in teams}
        matches = []
        for a, b in combinations(teams, 2):
            r = sim_match(a, b, strengths, league_avg, rng, stage="group")
            matches.append(r)
            sa, sb = r["score_a"], r["score_b"]
            standings[a]["gf"] += sa
            standings[a]["ga"] += sb
            standings[b]["gf"] += sb
            standings[b]["ga"] += sa
            if sa > sb:
                standings[a]["pts"] += 3
                standings[a]["w"] += 1
                standings[b]["l"] += 1
            elif sa < sb:
                standings[b]["pts"] += 3
                standings[b]["w"] += 1
                standings[a]["l"] += 1
            else:
                standings[a]["pts"] += 1
                standings[b]["pts"] += 1
                standings[a]["d"] += 1
                standings[b]["d"] += 1
        # tri : pts, diff, gf
        ordered = sorted(
            standings.items(),
            key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]), -kv[1]["gf"]),
        )
        group_results[letter] = {
            "teams": teams,
            "standings": ordered,
            "matches": matches,
        }
        # 3e = index 2
        t3_team, t3_stats = ordered[2]
        t3_stats["group"] = letter
        third_place.append((t3_team, t3_stats))
    return group_results, third_place


def rank_thirds(third_place):
    """Classe les 3e pour designer les 8 meilleurs qui se qualifient.
    Criteres : points, diff, gf.
    """
    return sorted(
        third_place,
        key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]), -kv[1]["gf"]),
    )


def build_knockout_bracket(group_results, third_ranked):
    """Construit le bracket R32 selon la regle FIFA 2026.
    - W_i vs T_(9-i)  pour i=1..8
    - W_9..W_12 vs R_1..R_4 (les 4 runners-up les mieux classes)
    - R_5..R_12 apparies 2 a 2 : R5-R6, R7-R8, R9-R10, R11-R12
    Renvoie une liste [(home, away), ...] de 16 matchs.
    """
    winners = [group_results[L]["standings"][0][0] for L in "ABCDEFGHIJKL"]
    runners = [group_results[L]["standings"][1][0] for L in "ABCDEFGHIJKL"]
    # les 8 meilleurs 3e
    best8 = [t[0] for t in third_ranked[:8]]

    pairs = []
    # W1..W8 vs T8..T1
    for i in range(8):
        pairs.append((winners[i], best8[7 - i]))
    # W9..W12 vs R1..R4
    for i in range(4):
        pairs.append((winners[8 + i], runners[i]))
    # R5..R12 (8 restants) apparies 2 a 2
    rest_runners = runners[4:]
    for i in range(0, 8, 2):
        pairs.append((rest_runners[i], rest_runners[i + 1]))
    return pairs


def play_knockout_bracket(r32_pairs, strengths, league_avg, rng,
                          sim_match=simulate_match):
    """Joue R32, R16, QF, SF, F. Renvoie le bracket complet + champion."""
    bracket = {}
    current = r32_pairs
    for stage in STAGE_ORDER:
        next_round = []
        matches = []
        for a, b in current:
            r = sim_match(a, b, strengths, league_avg, rng, stage=stage)
            matches.append(r)
            winner = r["team_a"] if r["winner"] == "home" else r["team_b"]
            next_round.append(winner)
        bracket[stage] = matches
        # Prepare le tour suivant (rien apres la finale)
        current = []
        for i in range(0, len(next_round) - 1, 2):
            current.append((next_round[i], next_round[i + 1]))
    champion = next_round[0] if next_round else None
    f_match = bracket["F"][0]
    runner_up = f_match["team_b"] if f_match["winner"] == "home" else f_match["team_a"]
    return bracket, champion, runner_up


def simulate_tournament(strengths, league_avg, rng, sim_match=simulate_match,
                        groups=None):
    """Pipeline complet : groupes + bracket. Renvoie un dict complet."""
    if groups is None:
        groups = WC_2026_GROUPS
    group_results, third_place = play_group_stage(groups, strengths, league_avg, rng, sim_match)
    third_ranked = rank_thirds(third_place)
    r32_pairs = build_knockout_bracket(group_results, third_ranked)
    bracket, champion, runner_up = play_knockout_bracket(
        r32_pairs, strengths, league_avg, rng, sim_match
    )
    return {
        "group_results": group_results,
        "third_ranked": third_ranked,
        "r32_pairs": r32_pairs,
        "bracket": bracket,
        "champion": champion,
        "runner_up": runner_up,
    }
