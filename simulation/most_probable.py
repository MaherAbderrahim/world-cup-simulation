"""
most_probable.py - Reconstruction du tournoi "le plus probable" depuis les AGREATS.

PROBLEME RESOLU (F-NEW / bug France) : avant, _build_most_probable_scenario
utilisait sample_sim['group_results'] (un sample aleatoire) pour determiner
qui finissait 1er/2e/3e dans chaque groupe. Resultat : si la France finissait
3e dans le sample median, elle etait absente du most probable.

NOUVELLE LOGIQUE :
- Group stage : argmax des qualification_probs par groupe (vrai argmax)
- R32 pairing : suit la regle FIFA 2026 avec les top-2 par groupe + 8 meilleurs 3e
- R32, R16, QF, SF, F : argmax des match_slot_winner_probs (deja en place)
- Scores : mode de match_score_dist pour chaque slot (deja corrige en F3)
"""

from __future__ import annotations
import numpy as np
from collections import Counter
from data.qualified_teams_2026 import WC_2026_GROUPS
from simulation.tournament_engine import STAGE_ORDER


def _best_8_thirds_from_aggregates(finals, group_letters):
    """Selectionne les 8 meilleurs 3e parmi les groupes, base sur la 3e place aggregate.

    Pour chaque groupe, le '3e le plus probable' est l'argmax de P(etre 3e) parmi
    les equipes du groupe. On classe les 3es par P(etre 3e) * P(se qualifier comme 3e).
    """
    third_probs = {}
    for L in group_letters:
        teams = WC_2026_GROUPS[L]
        # Pour chaque equipe, sa P d'etre 3e = P(qualifie) - P(top 1) - P(top 2)
        # Approximation : on prend P(qualifie) et on classe par 3e position
        probs = sorted([(t, finals['qualification_probs'].get(t, 0)) for t in teams],
                       key=lambda x: -x[1])
        # 3e = 3eme dans le classement par qualif
        third_team, third_p = probs[2]
        third_probs[L] = (third_team, third_p)
    # Classer les 3es par P decroissante et garder les 8 premiers
    ranked = sorted(third_probs.items(), key=lambda x: -x[1][1])
    best8_letters = [L for L, _ in ranked[:8]]
    best8_teams = [third_probs[L][0] for L in best8_letters]
    return best8_teams, best8_letters


def _r32_pairs_from_aggregates(finals):
    """Construit les paires R32 en utilisant les AGRÉGATS (pas le sample sim)."""
    group_letters = "ABCDEFGHIJKL"
    # 1ers et 2es par groupe (argmax qualification_probs)
    winners = []
    runners = []
    for L in group_letters:
        teams = WC_2026_GROUPS[L]
        probs = sorted([(t, finals['qualification_probs'].get(t, 0)) for t in teams],
                       key=lambda x: -x[1])
        winners.append((L, probs[0][0], probs[0][1]))
        runners.append((L, probs[1][0], probs[1][1]))
    # Meilleurs 3es
    best8_thirds, best8_letters = _best_8_thirds_from_aggregates(finals, group_letters)

    # Regle FIFA 2026 : W_i vs T_(9-i) pour i=1..8 (T8 = moins bon des 8)
    # C'est une simplification - en realite la FIFA definit 11 combinaisons possibles
    pairs = []
    for i in range(8):
        w_letter, w_team, w_p = winners[i]
        # best8_thirds[7-i] = le 8e meilleur 3e (le moins bon)
        t_team = best8_thirds[7 - i]
        pairs.append((w_team, t_team))

    # W9..W12 vs R1..R4
    for i in range(4):
        pairs.append((winners[8 + i][1], runners[i][1]))

    # R5..R12 apparies 2 a 2 par lettre de groupe (proxy pour proximite geo)
    rest_runners = [r[1] for r in runners[4:]]
    for i in range(0, 8, 2):
        pairs.append((rest_runners[i], rest_runners[i + 1]))

    return pairs, winners, runners, best8_thirds


def _group_standings_from_aggregates(finals):
    """Reconstruit un group_results synthetique base sur les agregats.

    Renvoie une structure compatible avec tournament_engine.build_knockout_bracket.
    """
    group_results = {}
    for L, teams in WC_2026_GROUPS.items():
        # Trier par qualification_probs decroissant
        sorted_teams = sorted(teams, key=lambda t: -finals['qualification_probs'].get(t, 0))
        # Construire un standings synthetique (on n'a pas de stats exactes par groupe en aggregate)
        # mais l'ordre est correct
        standings = []
        for rank, team in enumerate(sorted_teams):
            standings.append((team, {
                "pts": 9 - rank * 3,  # proxy: 9 pour 1er, 6 pour 2e, 3 pour 3e, 0 pour 4e
                "gf": 5 - rank,
                "ga": rank,
                "w": 3 - rank,
                "d": 0,
                "l": rank,
            }))
        group_results[L] = {
            "teams": teams,
            "standings": standings,
            "matches": [],  # pas de matchs detailles en aggregate
            "is_synthetic": True,
        }
    return group_results


def _group_match_list_from_aggregates(finals):
    """Reconstruit les matchs de groupe (6 par groupe) avec les scores MODAUX.

    Pour chaque combinaison de 2 equipes dans un groupe, on cherche le mode
    de match_score_dist pour le(s) slot(s) correspondants. Comme on n'a pas
    de slot id pour les matchs de groupe, on prend la moyenne des lambdas.
    """
    from simulation.match_engine import expected_goals_pair, match_probabilities
    # Note : les matchs de groupe ne sont pas dans match_score_dist (seulement
    # les matchs de bracket le sont). On doit les reconstruire via Poisson.
    # Pour chaque groupe, on genere les 6 matchs (round-robin) avec les probas
    # les plus probables (mode de Poisson)
    group_results = {}
    for L, teams in WC_2026_GROUPS.items():
        standings_dict = {t: {"pts": 0, "gf": 0, "ga": 0, "w": 0, "d": 0, "l": 0} for t in teams}
        matches = []
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                a, b = teams[i], teams[j]
                sa = finals['strengths'].get(a, {"attack": 1.0, "defense": 1.0})
                sb = finals['strengths'].get(b, {"attack": 1.0, "defense": 1.0})
                league_avg = finals.get('league_avg', 1.35)
                lam_a, lam_b = expected_goals_pair(sa['attack'], sb['defense'],
                                                    sb['attack'], sa['defense'], league_avg)
                p_h, p_d, p_a = match_probabilities(lam_a, lam_b, max_goals=10)
                # Mode Poisson : trouver le score le plus probable
                best_score = (0, 0)
                best_p = -1
                for sa_ in range(8):
                    for sb_ in range(8):
                        from scipy.stats import poisson
                        p = poisson.pmf(sa_, lam_a) * poisson.pmf(sb_, lam_b)
                        if p > best_p:
                            best_p = p
                            best_score = (sa_, sb_)
                sa_score, sb_score = best_score
                matches.append({
                    "team_a": a, "team_b": b,
                    "score_a": sa_score, "score_b": sb_score,
                    "winner": "home" if sa_score > sb_score else ("away" if sb_score > sa_score else "draw"),
                    "lambda_a": float(lam_a), "lambda_b": float(lam_b),
                    "p_home_win": float(p_h), "p_draw": float(p_d), "p_away_win": float(p_a),
                    "stage": "group",
                })
                standings_dict[a]["gf"] += sa_score
                standings_dict[a]["ga"] += sb_score
                standings_dict[b]["gf"] += sb_score
                standings_dict[b]["ga"] += sa_score
                if sa_score > sb_score:
                    standings_dict[a]["pts"] += 3
                    standings_dict[a]["w"] += 1
                    standings_dict[b]["l"] += 1
                elif sa_score < sb_score:
                    standings_dict[b]["pts"] += 3
                    standings_dict[b]["w"] += 1
                    standings_dict[a]["l"] += 1
                else:
                    standings_dict[a]["pts"] += 1
                    standings_dict[b]["pts"] += 1
                    standings_dict[a]["d"] += 1
                    standings_dict[b]["d"] += 1
        ordered = sorted(
            standings_dict.items(),
            key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]), -kv[1]["gf"]),
        )
        group_results[L] = {
            "teams": teams,
            "standings": ordered,
            "matches": matches,
            "is_synthetic": True,
        }
    return group_results


def build_most_probable(finals, strengths):
    """Construit le tournoi 'le plus probable' DEPUIS LES AGREGATS.

    Args:
        finals: dict des resultats agreges (champion_probs, qualification_probs, etc.)
        strengths: dict {team: {attack, defense}} utilise pour reconstruire les matchs de groupe

    Returns:
        dict avec :
        - group_results : 12 groupes avec matchs detailles (mode Poisson) + standings
        - bracket : R32 -> F avec scores modaux et winners argmax
        - champion, runner_up
        - label, is_synthetic
    """
    # Enrichir finals avec strengths et league_avg pour la reconstruction des groupes
    finals_local = dict(finals)
    finals_local['strengths'] = strengths
    if 'league_avg' not in finals_local:
        finals_local['league_avg'] = 1.35

    # 1. Group stage : 6 matchs par groupe avec scores modaux + standings
    group_results = _group_match_list_from_aggregates(finals_local)
    # Convertir en dict pour build_knockout_bracket (qui prend group_results)
    # Note : build_knockout_bracket prend les 1ers/2es/3es depuis standings
    # Mais on a besoin d'un third_ranked pour la regle FIFA 2026
    third_place = []
    for L, info in group_results.items():
        t3_team, t3_stats = info['standings'][2]
        t3_stats['group'] = L
        third_place.append((t3_team, t3_stats))
    third_ranked = sorted(
        third_place,
        key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]), -kv[1]["gf"]),
    )

    # 2. R32 pairs : via la regle FIFA 2026
    pairs_r32, _, _, _ = _r32_pairs_from_aggregates(finals_local)
    # Verifier que toutes les paires sont valides (parfois des paires sont vides si pas de qualif)
    pairs_r32 = [(a, b) for a, b in pairs_r32 if a and b]

    # 3. Bracket : argmax winner + mode score pour chaque slot
    bracket = {}
    current_pairs = pairs_r32
    for stage in STAGE_ORDER:
        matches = []
        winners_next = []
        for slot, (a, b) in enumerate(current_pairs):
            key = f"{stage}_s{slot}"
            slot_probs = finals_local["match_slot_winner_probs"].get(key, {a: 0.5, b: 0.5})
            # Winner = argmax
            best = max([a, b], key=lambda t: slot_probs.get(t, 0.0))
            # Score = mode de match_score_dist
            score_dist = finals_local.get("match_score_dist", {}).get(key, {})
            sa, sb = 1, 0
            if score_dist:
                best_score_str, _ = max(score_dist.items(), key=lambda x: x[1])
                try:
                    sa, sb = map(int, best_score_str.split("-"))
                except (ValueError, AttributeError):
                    sa, sb = 1, 0
            if sa == sb:
                sa, sb = (1, 0) if best == a else (0, 1)
            actual_winner = a if sa > sb else (b if sb > sa else best)
            matches.append({
                "team_a": a, "team_b": b, "score_a": sa, "score_b": sb,
                "winner": "home" if actual_winner == a else "away",
                "p_a": slot_probs.get(a, 0.0), "p_b": slot_probs.get(b, 0.0),
                "stage": stage,
            })
            winners_next.append(actual_winner)
        bracket[stage] = matches
        # Preparer le tour suivant
        current_pairs = []
        for i in range(0, len(winners_next) - 1, 2):
            current_pairs.append((winners_next[i], winners_next[i + 1]))

    f_match = bracket["F"][0] if bracket.get("F") else None
    runner_up = None
    if f_match:
        runner_up = f_match["team_b"] if f_match["winner"] == "home" else f_match["team_a"]

    return {
        "group_results": group_results,
        "third_ranked": third_ranked,
        "r32_pairs": pairs_r32,
        "bracket": bracket,
        "champion": winners_next[0] if winners_next else None,
        "runner_up": runner_up,
        "is_synthetic": True,
        "label": "Most Probable World Cup Timeline (from aggregates)",
    }
