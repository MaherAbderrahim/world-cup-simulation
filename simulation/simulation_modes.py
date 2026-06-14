"""
simulation_modes.py - 3 modes de simulation pour differents usages contenu.

MODE 1 - PROBABILISTIC (realiste) :
  Renvoie les AGREGATS de n_sims Monte Carlo. Pour contenu data-driven :
  "France a 95% de chances de se qualifier".

MODE 2 - MOST LIKELY TOURNAMENT (storyline) :
  Renvoie UN tournoi deterministe construit depuis les agregats (herite de
  most_probable.py). Pour Reels avec un narratif clair : "Le parcours le
  plus probable de la France".

MODE 3 - VARIANCE / RANDOM SCENARIO (viral) :
  Renvoie UNE simulation aleatoire parmi les n_sims stockees. Pour Reels
  sur les upsets et les matchs fous. Garantit que le resultat est REALISTE
  (tire des sims reelles) mais permet les surprises (peut etre le chaos
  scenario si dispo).
"""

from __future__ import annotations
import numpy as np
from simulation.simulator import run_monte_carlo
from simulation.most_probable import build_most_probable


def run_mode_1_probabilistic(strengths, league_avg, n_sims=1000, seed=42,
                              track_team="France", batch_size=5000,
                              keep_brackets=200, on_progress=None):
    """MODE 1 : simulation probabiliste complete. Renvoie les agregats.

    Output : dict avec champion_probs, qualification_probs, stage_reach_probs,
    tunisia_summary, sample_sim, all_brackets.
    """
    return run_monte_carlo(
        strengths, league_avg, n_sims=n_sims, seed=seed,
        track_team=track_team, batch_size=batch_size,
        on_progress=on_progress, keep_brackets=keep_brackets, keep_sample=True,
    )


def run_mode_2_most_likely(finals, strengths):
    """MODE 2 : tournoi 'le plus probable' depuis les agregats.

    Args:
        finals: sortie de run_mode_1_probabilistic
        strengths: dict {team: {attack, defense}}

    Output : dict avec group_results (12 groupes, matchs detailles), bracket R32->F,
    champion, runner_up. Tous les scores sont modaux, tous les winners sont argmax.
    """
    return build_most_probable(finals, strengths)


def run_mode_3_variance(finals, mode="random", seed=None):
    """MODE 3 : un scenario aleatoire parmi les sims stockees.

    Args:
        finals: sortie de run_mode_1_probabilistic
        mode: 'random' (une sim au hasard), 'chaos' (la plus improbable),
              'median' (la plus proche de la mediane par total de buts),
              'best' (celle ou la track_team a le mieux performe)
        seed: graine aleatoire (pour 'random')

    Output : dict sim complet (meme format que simulate_tournament).
    """
    brackets = finals.get("all_brackets", [])
    if not brackets:
        # Fallback : sample_sim
        return finals.get("sample_sim")

    if mode == "chaos":
        return finals.get("best_chaos_sim") or brackets[0]
    if mode == "median":
        return finals.get("sample_sim") or brackets[0]
    if mode == "best":
        track_team = finals.get("track_team", "Tunisia")
        # Trouver la sim ou track_team a atteint le stade le plus avance
        from simulation.tournament_engine import STAGE_ORDER
        best_sim = None
        best_stage_idx = -1
        for sim in brackets:
            # Trouver le stade le plus avance atteint par track_team
            stage_idx = -1
            for stage in STAGE_ORDER:
                for m in sim["bracket"].get(stage, []):
                    if track_team in (m["team_a"], m["team_b"]):
                        stage_idx = max(stage_idx, STAGE_ORDER.index(stage))
            if stage_idx > best_stage_idx:
                best_stage_idx = stage_idx
                best_sim = sim
        return best_sim or brackets[0]
    # mode == 'random' (defaut)
    rng = np.random.default_rng(seed)
    idx = int(rng.integers(0, len(brackets)))
    return brackets[idx]


def get_mode_summary(finals, most_likely, variance_sim, track_team="France"):
    """Genere un resume compact des 3 modes pour affichage UI."""
    summary = {
        "mode_1_probabilistic": {
            "n_sims": finals.get("n_sims", 0),
            f"{track_team}_qualif_pct": round(
                100 * finals.get("qualification_probs", {}).get(track_team, 0), 2
            ),
            f"{track_team}_R32_pct": round(
                100 * finals.get("stage_reach_probs", {}).get("R32", {}).get(track_team, 0), 2
            ),
            "top_3_champions": sorted(
                finals.get("champion_probs", {}).items(), key=lambda x: -x[1]
            )[:3],
        },
        "mode_2_most_likely": {
            "champion": most_likely.get("champion"),
            "runner_up": most_likely.get("runner_up"),
            f"{track_team}_in_bracket": track_team in {
                m["team_a"] for stage in most_likely["bracket"] for m in most_likely["bracket"][stage]
            } or track_team in {
                m["team_b"] for stage in most_likely["bracket"] for m in most_likely["bracket"][stage]
            },
            f"{track_team}_group_letter": next(
                (L for L, info in most_likely["group_results"].items()
                 if any(track_team == t for t, _ in info["standings"])),
                None
            ),
            f"{track_team}_group_position": next(
                (i + 1 for L, info in most_likely["group_results"].items()
                 for i, (t, _) in enumerate(info["standings"]) if t == track_team),
                None
            ),
        },
        "mode_3_variance": {
            "mode_used": "random" if variance_sim else "none",
            "champion": variance_sim.get("champion") if variance_sim else None,
            f"{track_team}_in_bracket": (
                track_team in {
                    m["team_a"] for stage in variance_sim["bracket"] for m in variance_sim["bracket"][stage]
                } or track_team in {
                    m["team_b"] for stage in variance_sim["bracket"] for m in variance_sim["bracket"][stage]
                }
            ) if variance_sim else False,
            f"{track_team}_group_letter": next(
                (L for L, info in variance_sim["group_results"].items()
                 if any(track_team == t for t, _ in info["standings"])),
                None
            ) if variance_sim else None,
        },
    }
    return summary
