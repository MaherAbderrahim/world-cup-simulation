"""
video/timeline.py - Construit la timeline complete d'une simulation pour la video.

Transforme un sim complet (groupes + bracket) en une suite d'evenements
horodates pour le rendu video :
- matchdays 1, 2, 3 (avec standings apres chaque MD)
- bracket R32 -> F (avec winner qui avance)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TimelineEvent:
    """Un evenement unitaire a un temps donne."""
    t: float
    kind: str  # "match_result", "standings_update", "transition", etc.
    data: dict


@dataclass
class Timeline:
    """Sequence complete d'evenements pour generer les frames."""
    events: list = field(default_factory=list)
    fps: int = 30
    total_duration: float = 25.0  # secondes

    def add(self, t: float, kind: str, data: dict):
        self.events.append(TimelineEvent(t=t, kind=kind, data=data))

    def frame_count(self):
        return int(self.total_duration * self.fps)

    def events_at(self, frame_idx: int) -> list:
        """Tous les evenements qui se declenchent a cette frame."""
        t_now = frame_idx / self.fps
        return [e for e in self.events if abs(e.t - t_now) < 0.001]


def organize_group_matchdays(sim: dict) -> list:
    """Regroupe les matchs d'un sim par matchday (MD1=2 matchs, MD2=2, MD3=2).

    Convention FIFA : dans un groupe de 4, MD1 = matchs 1-2, MD2 = matchs 3-4,
    MD3 = matchs 5-6.

    Returns: list of [md1, md2, md3], chaque md = dict {group: [matches]}
    """
    matchdays = [{}, {}, {}]
    for letter, info in sim["group_results"].items():
        matches = info["matches"]
        for i, m in enumerate(matches):
            md_idx = min(i // 2, 2)
            matchdays[md_idx].setdefault(letter, []).append(m)
    return matchdays


def build_timeline_from_sim(sim: dict, target_duration: float = 22.0) -> Timeline:
    """Construit la timeline complete a partir d'une simulation.

    Phases:
    - 0-2s : HOOK
    - 2-3.5s : INTRO (12 groupes)
    - 3.5-9.5s : 3 matchdays (2s chacun)
    - 9.5-11s : STANDINGS finaux
    - 11-12.5s : TRANSITION
    - 12.5-14s : BRACKET REVEAL
    - 14-16.5s : R32
    - 16.5-18.5s : R16
    - 18.5-20s : QF
    - 20-21.5s : SF
    - 21.5-22s : FINAL
    """
    timeline = Timeline(total_duration=target_duration)

    # HOOK
    timeline.add(0.0, "hook", {"text": "QUI GAGNERA LA CDM 2026 ?"})
    timeline.add(0.8, "hook", {"text": "10 000 SIMULATIONS", "subtext": "Monte Carlo"})

    # INTRO : 12 groupes
    timeline.add(2.0, "intro_groups", {})

    # MATCHDAYS
    matchdays = organize_group_matchdays(sim)
    md_t0 = 3.5
    md_duration = 2.0
    for md_idx, md_data in enumerate(matchdays):
        t0 = md_t0 + md_idx * md_duration
        timeline.add(t0, "matchday_start", {"matchday": md_idx + 1})
        for letter, matches in md_data.items():
            timeline.add(t0 + 0.2, "matchday_results", {
                "matchday": md_idx + 1,
                "group": letter,
                "matches": matches,
            })
        timeline.add(t0 + 1.5, "standings_after_matchday", {
            "matchday": md_idx + 1,
            "standings": {
                L: info["standings"] for L, info in sim["group_results"].items()
            },
        })

    # TRANSITION "QUALIFIED TEAMS"
    t_trans = md_t0 + 3 * md_duration  # 9.5s
    timeline.add(t_trans, "transition", {"text": "QUALIFIED TEAMS"})
    timeline.add(t_trans + 0.8, "bracket_reveal", {})

    # BRACKET ROUNDS
    bracket = sim["bracket"]
    stage_t0 = t_trans + 1.5  # 11s
    stage_durations = {
        "R32": 2.5,
        "R16": 2.0,
        "QF": 1.5,
        "SF": 1.5,
        "F": 1.5,
    }
    t_cur = stage_t0
    for stage_code, dur in stage_durations.items():
        matches = bracket.get(stage_code, [])
        timeline.add(t_cur, "round_start", {"stage": stage_code, "n": len(matches)})
        timeline.add(t_cur + 0.3, "round_matches", {"stage": stage_code, "matches": matches})
        timeline.add(t_cur + dur - 0.3, "round_complete", {"stage": stage_code})
        t_cur += dur

    # CHAMPION
    champ = sim.get("champion", "?")
    timeline.add(t_cur, "champion", {"team": champ, "runner_up": sim.get("runner_up", "?")})
    timeline.add(t_cur + 0.2, "end", {})

    timeline.total_duration = min(t_cur + 1.5, target_duration)
    return timeline


def expand_timeline_to_frames(timeline: Timeline) -> list:
    """Convertit la timeline en liste de frames avec leur etat complet.

    Returns: list de dicts, un par frame, avec l'etat courant a afficher.
    """
    frames = []
    matchdays = None
    sim_data = timeline.events[0].data if timeline.events else {}

    for frame_idx in range(timeline.frame_count()):
        t = frame_idx / timeline.fps
        state = {
            "t": t,
            "phase": "idle",
            "active_matchday": None,
            "active_round": None,
            "champion": None,
        }
        # Determiner la phase
        if t < 2.0:
            state["phase"] = "hook"
        elif t < 3.5:
            state["phase"] = "intro"
        elif t < 9.5:
            md_idx = int((t - 3.5) / 2.0)
            md_t = (t - 3.5) % 2.0
            state["active_matchday"] = md_idx + 1
            if md_t < 0.2:
                state["phase"] = "md_intro"
            elif md_t < 1.5:
                state["phase"] = "md_results"
            else:
                state["phase"] = "md_standings"
        elif t < 10.5:
            state["phase"] = "transition"
        elif t < 11.0:
            state["phase"] = "bracket_reveal"
        else:
            # Rounds
            rounds_t = [(11.0, 13.5, "R32"), (13.5, 15.5, "R16"),
                        (15.5, 17.0, "QF"), (17.0, 18.5, "SF"),
                        (18.5, 20.0, "F")]
            for t0, t1, stage in rounds_t:
                if t0 <= t < t1:
                    state["active_round"] = stage
                    rt = t - t0
                    if rt < 0.3:
                        state["phase"] = "round_intro"
                    elif rt < 1.2:
                        state["phase"] = "round_results"
                    else:
                        state["phase"] = "round_complete"
                    break
            if t >= 20.0:
                state["phase"] = "champion"
        frames.append(state)
    return frames
