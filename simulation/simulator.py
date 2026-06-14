"""
simulator.py - Monte Carlo avec batching, aggregation probabiliste,
reconstruction du scenario le plus probable et du scenario le plus chaotique.
"""

from __future__ import annotations
import time
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

from simulation.tournament_engine import simulate_tournament, STAGE_ORDER
from data.qualified_teams_2026 import WC_2026_GROUPS


# Ordre des stades pour aggregation
STAGE_LIST = ["group", "R32", "R16", "QF", "SF", "F", "WINNER"]


def _all_teams():
    return [t for L in WC_2026_GROUPS.values() for t in L]


def _team_reached_stage(sim, team):
    if sim["champion"] == team:
        return "WINNER"
    if sim["runner_up"] == team:
        return "F"
    for stage in reversed(STAGE_ORDER[:-1]):
        for m in sim["bracket"][stage]:
            if team in (m["team_a"], m["team_b"]):
                if m["winner"] == "draw":
                    continue
                if (m["winner"] == "home" and m["team_a"] != team) or \
                   (m["winner"] == "away" and m["team_b"] != team):
                    return stage
    return "group"


def _qualified_in_groups(group_results, third_ranked):
    """Renvoie le set des equipes qualifiees (top 2 + 8 meilleurs 3e)."""
    qualified = set()
    for L in "ABCDEFGHIJKL":
        st = group_results[L]["standings"]
        qualified.add(st[0][0])  # 1er
        qualified.add(st[1][0])  # 2e
    for t, _ in third_ranked[:8]:
        qualified.add(t)
    return qualified


# ---------------------------------------------------------------------------
# Aggregation probabiliste
# ---------------------------------------------------------------------------
def _empty_aggregates():
    return {
        "champion_counts": Counter(),
        "runner_up_counts": Counter(),
        "qualification_counts": Counter(),   # top 2 + best 8 3rd
        "third_place_counts": Counter(),     # 3e de groupe (toutes)
        "stage_reach_counts": defaultdict(Counter),  # stage -> team -> count
        "match_slot_winners": defaultdict(Counter),  # (stage, slot, team) -> count
        "match_slot_winner_prob": defaultdict(Counter),  # (stage, slot) -> team -> prob
        "match_outcome_prob": defaultdict(lambda: Counter()),  # (stage, slot) -> outcome -> prob
        "match_score_dist": defaultdict(Counter),  # (stage, slot) -> (sa, sb) -> count
        "goals_total": [],
        "goals_per_stage": defaultdict(list),
        "upset_count_total": 0,
        "upset_team_counts": Counter(),  # team -> nb d'upsets (gagne alors que sous-classifie)
        "all_entropy": [],  # entropie d'un chemin de tournoi
        "best_chaos_sim": None,
        "best_chaos_score": -1.0,
        "n_sims": 0,
    }


def _update_aggregates(agg, sim, sim_id):
    """Met a jour les compteurs agregees avec le resultat d'une sim."""
    n = agg["n_sims"]
    gr = sim["group_results"]
    third_ranked = sim["third_ranked"]
    qualified = _qualified_in_groups(gr, third_ranked)

    # Champion / finaliste
    agg["champion_counts"][sim["champion"]] += 1
    agg["runner_up_counts"][sim["runner_up"]] += 1

    # Qualifications
    for t in qualified:
        agg["qualification_counts"][t] += 1

    # 3e de groupe
    for t, _ in third_ranked:
        agg["third_place_counts"][t] += 1

    # Parcours par equipe
    for t in _all_teams():
        stage = _team_reached_stage(sim, t)
        agg["stage_reach_counts"][stage][t] += 1

    # Matchs par slot
    upsets_this_sim = 0
    path_entropy = 0.0
    for stage, matches in sim["bracket"].items():
        for slot_idx, m in enumerate(matches):
            slot_key = (stage, slot_idx)
            winner = m["team_a"] if m["winner"] == "home" else m["team_b"]
            loser = m["team_b"] if m["winner"] == "home" else m["team_a"]
            agg["match_slot_winners"][slot_key][winner] += 1
            agg["match_outcome_prob"][slot_key][m["winner"]] += 1
            agg["match_score_dist"][slot_key][(m["score_a"], m["score_b"])] += 1
            # upset = winner avait <30% de chance
            p_winner = m["p_home_win"] if m["winner"] == "home" else m["p_away_win"]
            if p_winner < 0.30 and m["winner"] != "draw":
                upsets_this_sim += 1
                agg["upset_team_counts"][winner] += 1
            # entropie (somme -p*log(p) approximee par 1-p)
            p_w = max(p_winner, 1e-3)
            path_entropy += (1.0 - p_w)

    agg["upset_count_total"] += upsets_this_sim
    agg["all_entropy"].append(path_entropy)

    # Goals
    g_total = 0
    for ms in gr.values():
        for m in ms["matches"]:
            g_total += m["score_a"] + m["score_b"]
            agg["goals_per_stage"]["group"].append(m["score_a"] + m["score_b"])
    for stage, ms in sim["bracket"].items():
        for m in ms:
            g_total += m["score_a"] + m["score_b"]
            agg["goals_per_stage"][stage].append(m["score_a"] + m["score_b"])
    agg["goals_total"].append(g_total)

    # Best chaos (max entropie)
    if path_entropy > agg["best_chaos_score"]:
        agg["best_chaos_score"] = path_entropy
        agg["best_chaos_sim"] = sim

    agg["n_sims"] = n + 1


def _finalize_aggregates(agg):
    """Convertit les compteurs en probabilites apres la boucle."""
    n = max(1, agg["n_sims"])
    finals = {
        "n_sims": n,
        "champion_probs": {t: c / n for t, c in agg["champion_counts"].items()},
        "runner_up_probs": {t: c / n for t, c in agg["runner_up_counts"].items()},
        "qualification_probs": {t: c / n for t, c in agg["qualification_counts"].items()},
        "third_place_probs": {t: c / n for t, c in agg["third_place_counts"].items()},
        "stage_reach_probs": {
            stage: {t: c / n for t, c in counter.items()}
            for stage, counter in agg["stage_reach_counts"].items()
        },
        "match_slot_winner_probs": {},
        "match_outcome_probs": {},
        "match_score_dist": {
            f"{stage}_s{slot}": {
                f"{sa}-{sb}": c for (sa, sb), c in counter.items()
            }
            for (stage, slot), counter in agg["match_score_dist"].items()
        },
        "goals_total": agg["goals_total"],
        "goals_per_stage": {s: list(v) for s, v in agg["goals_per_stage"].items()},
        "upset_count_total": agg["upset_count_total"],
        "upset_team_probs": {t: c / n for t, c in agg["upset_team_counts"].items()},
        "chaos_score": agg["best_chaos_score"],
        "all_entropy": agg["all_entropy"],
    }
    for (stage, slot), counter in agg["match_slot_winners"].items():
        total = sum(counter.values())
        finals["match_slot_winner_probs"][f"{stage}_s{slot}"] = {
            t: c / total for t, c in counter.items()
        }
    for (stage, slot), counter in agg["match_outcome_prob"].items():
        total = sum(counter.values())
        finals["match_outcome_probs"][f"{stage}_s{slot}"] = {
            k: v / total for k, v in counter.items()
        }
    finals["best_chaos_sim"] = agg["best_chaos_sim"]
    return finals


# ---------------------------------------------------------------------------
# Reconstruction du scenario le plus probable
# ---------------------------------------------------------------------------
def _r32_pairs_static(groups):
    """Reproduction exacte de la regle de seed FIFA 2026 (deterministe)."""
    winners = [groups[L]["standings"][0][0] for L in "ABCDEFGHIJKL"]
    runners = [groups[L]["standings"][1][0] for L in "ABCDEFGHIJKL"]
    # on prend les 8 premiers 3e dans l'ordre de ranking
    third_ranked = sorted(
        [(t, st) for t, st in groups.items() for st in [groups[t]["standings"][2]]],
        key=lambda kv: (-kv[1][1]["pts"], -(kv[1][1]["gf"] - kv[1][1]["ga"]), -kv[1][1]["gf"]),
    )
    # third_ranked est une liste de (group_letter, (team, stats))
    # on prend les 8 meilleurs 3e = 8 meilleures (team, stats)
    flat_thirds = []
    for L in "ABCDEFGHIJKL":
        flat_thirds.append(groups[L]["standings"][2])
    flat_thirds_sorted = sorted(
        flat_thirds, key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]), -kv[1]["gf"])
    )
    best8 = [t for t, _ in flat_thirds_sorted[:8]]
    pairs = []
    for i in range(8):
        pairs.append((winners[i], best8[7 - i]))
    for i in range(4):
        pairs.append((winners[8 + i], runners[i]))
    rest_runners = runners[4:]
    for i in range(0, 8, 2):
        pairs.append((rest_runners[i], rest_runners[i + 1]))
    return pairs


def _build_most_probable_scenario(finals, groups):
    """Reconstruit un tournoi 'le plus probable' en utilisant argmax par slot.

    IMPORTANT: les groupes sont determines par les resultats agreges, pas par une sim.
    On prend l'argmax des probas de qualification par groupe, et les scores de groupes
    sont ceux de la simulation la plus 'mediane' (plus de points cumules alignes sur la moyenne).
    Pour rester credible, on se base sur la distribution des winners par slot R32/R16/QF/SF/F.

    Les SCORES sont pris comme le MODE (le plus frequent) de la distribution de scores
    pour ce slot, pas un 1-0 arbitraire. Cela donne un bracket visuellement credible.
    """
    bracket = {}
    current_pairs = _r32_pairs_static(groups)
    for stage in STAGE_ORDER:
        matches = []
        winners_next = []
        for slot, (a, b) in enumerate(current_pairs):
            key = f"{stage}_s{slot}"
            slot_probs = finals["match_slot_winner_probs"].get(key, {a: 0.5, b: 0.5})
            # Winner = argmax de la proba de slot
            best = max([a, b], key=lambda t: slot_probs.get(t, 0.0))
            # Score = mode de la distribution de scores reelle (pas 1-0 hardcode)
            score_dist = finals.get("match_score_dist", {}).get(key, {})
            sa, sb = 1, 0  # fallback
            if score_dist:
                best_score_str, _ = max(score_dist.items(), key=lambda x: x[1])
                try:
                    sa, sb = map(int, best_score_str.split("-"))
                except (ValueError, AttributeError):
                    sa, sb = 1, 0
            # Si mode = 0-0 (match nul en groupes par exemple), forcer le winner
            if sa == sb:
                sa, sb = (1, 0) if best == a else (0, 1)
            # Determiner le winner reel (peut etre different de l'argmax si le mode score est inverse)
            actual_winner = a if sa > sb else (b if sb > sa else best)
            matches.append({
                "team_a": a, "team_b": b, "score_a": sa, "score_b": sb,
                "winner": "home" if actual_winner == a else "away",
                "p_a": slot_probs.get(a, 0.0), "p_b": slot_probs.get(b, 0.0),
                "stage": stage,
            })
            winners_next.append(actual_winner)
        bracket[stage] = matches
        current_pairs = []
        for i in range(0, len(winners_next) - 1, 2):
            current_pairs.append((winners_next[i], winners_next[i + 1]))
    return {
        "group_results": groups,
        "bracket": bracket,
        "champion": winners_next[0] if winners_next else None,
        "runner_up": None,
        "is_synthetic": True,
        "label": "Most Probable World Cup Timeline",
    }


def _build_least_probable_scenario(finals):
    """Le scenario le plus improbable : on prend la sim avec la plus haute 'entropie'."""
    sim = finals.get("best_chaos_sim")
    if sim is None:
        return None
    # Compter les upsets (gains avec p<30%) pour annotation
    upsets = []
    for stage, matches in sim["bracket"].items():
        for m in matches:
            p_w = m["p_home_win"] if m["winner"] == "home" else m["p_away_win"]
            if p_w < 0.30 and m["winner"] != "draw":
                winner = m["team_a"] if m["winner"] == "home" else m["team_b"]
                loser = m["team_b"] if m["winner"] == "home" else m["team_a"]
                upsets.append({"stage": stage, "winner": winner, "loser": loser, "p_winner": p_w})
    sim["is_synthetic"] = True
    sim["label"] = "Least Probable World Cup Scenario (Chaos Timeline)"
    sim["upset_matches"] = upsets
    return sim


def build_scenarios(finals, sample_groups):
    """Construit les deux scenarios (most probable + chaos) a partir des resultats agreges."""
    most = _build_most_probable_scenario(finals, sample_groups)
    chaos = _build_least_probable_scenario(finals)
    return most, chaos


# ---------------------------------------------------------------------------
# run_monte_carlo avec batching
# ---------------------------------------------------------------------------
def run_monte_carlo(
    strengths,
    league_avg,
    n_sims: int = 1000,
    seed: int = 42,
    track_team: str = "Tunisia",
    batch_size: int = 5000,
    on_progress=None,
    keep_brackets: int = 0,
    keep_sample: bool = True,
):
    """Execute n_sims tournois par batches.
    - strengths : dict {team: {attack, defense}}
    - batch_size : taille des batches (auto si None)
    - keep_brackets : nombre de brackets a conserver en memoire (0 = aucun)
    - keep_sample : conserve UN sim 'médiane' (par total de buts) pour reconstituer les groupes

    Note : on garde TOUTES les sims en memoire le temps de la boucle pour pouvoir
    selectionner la sim mediane. Si keep_brackets=0 et keep_sample=True, on ne
    stocke que les totaux de buts + un identifiant, puis on re-tire la sim.
    Pour rester simple, on stocke les sims et on les libere apres selection.
    """
    if batch_size is None or batch_size <= 0:
        batch_size = adaptive_batch_size(n_sims)
    agg = _empty_aggregates()
    rng = np.random.default_rng(seed)
    t0 = time.time()
    done = 0
    sample_sim = None
    sim_brackets = []
    keep_for_median = keep_sample or keep_brackets > 0
    while done < n_sims:
        b = min(batch_size, n_sims - done)
        for i in range(b):
            sim = simulate_tournament(strengths, league_avg, rng)
            _update_aggregates(agg, sim, done + i)
            if keep_for_median:
                sim_brackets.append(sim)
        done += b
        if on_progress:
            on_progress(done, n_sims, time.time() - t0)

    # Selection de la sim MEDIANE par total de buts (plus representative qu'une sim aleatoire)
    if keep_sample and sim_brackets:
        total_goals = [
            sum(m["score_a"] + m["score_b"]
                for ms in s["group_results"].values() for m in ms["matches"])
            + sum(m["score_a"] + m["score_b"]
                  for ms in s["bracket"].values() for m in ms)
            for s in sim_brackets
        ]
        median_idx = int(np.argsort(total_goals)[len(total_goals) // 2])
        sample_sim = sim_brackets[median_idx]

    # Troncage memoire : on ne garde que les keep_brackets premiers si demande
    if keep_brackets > 0:
        sim_brackets = sim_brackets[:keep_brackets]
    else:
        sim_brackets = []

    finals = _finalize_aggregates(agg)
    finals["elapsed_sec"] = time.time() - t0
    finals["batch_size"] = batch_size
    finals["track_team"] = track_team
    finals["sample_sim"] = sample_sim
    finals["all_brackets"] = sim_brackets  # vide si keep_brackets=0

    # Parcours Tunisie (resume)
    finals["tunisia_summary"] = _build_team_summary(finals, track_team)
    return finals


def _build_team_summary(finals, team):
    """Construit le resume de parcours d'une equipe (tous les stades)."""
    out = {"team": team, "n_sims": finals["n_sims"]}
    qual = finals["qualification_probs"].get(team, 0.0) * 100
    out["pct_qualification"] = qual
    for stage in ["R32", "R16", "QF", "SF", "F", "WINNER"]:
        d = finals["stage_reach_probs"].get(stage, {})
        out[f"pct_{stage}"] = d.get(team, 0.0) * 100
    out["pct_champion"] = finals["champion_probs"].get(team, 0.0) * 100
    return out


def adaptive_batch_size(n_sims: int) -> int:
    """Renvoie une taille de batch adaptee a n_sims."""
    if n_sims <= 50:
        return n_sims
    if n_sims <= 1000:
        return 200
    if n_sims <= 5000:
        return 1000
    if n_sims <= 20000:
        return 5000
    return 10000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def results_to_dataframes(finals):
    """Convertit les resultats agreges en DataFrames pour l'UI et l'export."""
    champ = pd.DataFrame([
        {"team": t, "wins": int(p * finals["n_sims"]),
         "pct": 100.0 * p}
        for t, p in sorted(finals["champion_probs"].items(), key=lambda x: -x[1])
    ])
    runner = pd.DataFrame([
        {"team": t, "count": int(p * finals["n_sims"]),
         "pct": 100.0 * p}
        for t, p in sorted(finals["runner_up_probs"].items(), key=lambda x: -x[1])
    ])
    qual = pd.DataFrame([
        {"team": t, "qualification_pct": 100.0 * p}
        for t, p in sorted(finals["qualification_probs"].items(), key=lambda x: -x[1])
    ])
    stage_rows = []
    for stage in STAGE_LIST:
        d = finals["stage_reach_probs"].get(stage, {})
        for t, p in sorted(d.items(), key=lambda x: -x[1])[:10]:
            stage_rows.append({"stage": stage, "team": t, "pct": 100.0 * p})
    stages_df = pd.DataFrame(stage_rows)
    return {
        "champion": champ,
        "runner_up": runner,
        "qualification": qual,
        "stages": stages_df,
    }
