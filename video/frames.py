"""
video/frames.py - Renderer de frames pour chaque etat de la timeline.

Genere une image PIL 1080x1920 (9:16) pour chaque frame selon le state :
- hook, intro, matchday (results/standings), transition, bracket_reveal
- round (intro/results/complete), champion

Reutilise les fonctions de analysis/visualizations_modes.py.
"""
from __future__ import annotations
import os
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.visualizations_modes import (
    _load_font, _gradient_bg, _flag_or_emoji, _team_flag,
    BG, PANEL, ACCENT, ACCENT2, TEAL, RED, GREEN, TEXT, MUTED, GOLD,
)
from video.animations import (
    ease_in_out_cubic, ease_out_expo, ease_out_bounce,
    lerp, lerp_color, slide_in_offset, fade_alpha,
)

W, H = 1080, 1920  # 9:16 portrait


def _draw_text_centered(d, text, y, font, fill=TEXT, x_off=0, W=W):
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    d.text(((W - tw) // 2 + x_off, y), text, font=font, fill=fill)


def _get_flag(team, mapping_df, size=64):
    if mapping_df is None or mapping_df.empty:
        return None
    row = mapping_df.loc[mapping_df["team"] == team]
    if row.empty:
        return None
    p = row.iloc[0].get("flag_path")
    if not isinstance(p, str) or not os.path.exists(p):
        return None
    try:
        im = Image.open(p).convert("RGBA")
        im.thumbnail((size, size), Image.LANCZOS)
        return im
    except Exception:
        return None


def _draw_flag(canvas, team, mapping_df, x, y, size=64):
    flag = _get_flag(team, mapping_df, size=size)
    if flag is not None:
        canvas.paste(flag, (x, y), flag)


# ===========================================================================
# SCENES
# ===========================================================================
def render_hook_frame(t: float, sim: dict, mapping_df, progress: float) -> Image.Image:
    """Hook : grand titre + champion preview avec flash."""
    img = _gradient_bg(W, H, top=(5, 8, 15), bottom=(20, 25, 35))
    d = ImageDraw.Draw(img)
    # Flash blanc au tout debut
    if t < 0.15:
        flash = int(255 * (1 - t / 0.15) * 0.7)
        overlay = Image.new("RGBA", (W, H), (255, 255, 255, flash))
        img = img.convert("RGBA")
        img.alpha_composite(overlay)
        img = img.convert("RGB")
        d = ImageDraw.Draw(img)
    # Titre
    f_big = _load_font(110, bold=True)
    f_med = _load_font(48, bold=True)
    f_small = _load_font(36, bold=False)
    title = "QUI GAGNERA"
    sub = "LA CDM 2026 ?"
    _draw_text_centered(d, title, 600, f_big, fill=TEXT)
    _draw_text_centered(d, sub, 740, f_big, fill=ACCENT2)
    # Bottom : "10 000 simulations"
    if t > 0.8:
        alpha = min(1, (t - 0.8) / 0.3)
        _draw_text_centered(d, f"10 000 SIMULATIONS MONTE CARLO",
                              1300, f_med, fill=TEXT)
        _draw_text_centered(d, f"Mode Poisson modal", 1380, f_small, fill=MUTED)
    # Petit logo en bas
    _draw_text_centered(d, "WORLD CUP SIMULATION STUDIO",
                          H - 80, _load_font(28, bold=False), fill=MUTED)
    return img


def render_intro_groups_frame(t: float, sim: dict, mapping_df, progress: float) -> Image.Image:
    """Affiche les 12 groupes en grille 3x4 avec animation slide-in."""
    img = _gradient_bg(W, H)
    d = ImageDraw.Draw(img)
    f_title = _load_font(60, bold=True)
    _draw_text_centered(d, "PHASE DE GROUPES", 100, f_title, fill=TEXT)
    f_sub = _load_font(30, bold=False)
    _draw_text_centered(d, "12 groupes  -  4 equipes chacun", 170, f_sub, fill=MUTED)

    # 12 groupes en grille 3x4 (3 colonnes, 4 rangees)
    cols = 3
    rows = 4
    margin = 40
    grid_y_top = 230
    grid_y_bot = H - 120
    grid_w = W - 2 * margin
    grid_h = grid_y_bot - grid_y_top
    cw = grid_w // cols
    ch = grid_h // rows
    letters = list(sim["group_results"].keys())[:12]
    for i, L in enumerate(letters):
        col = i % cols
        row = i // cols
        x0 = margin + col * cw + 8
        y0 = grid_y_top + row * ch + 8
        # Slide-in : chaque groupe apparait avec un delai different
        local_t = progress - i * 0.04
        if local_t < 0:
            offset = 200
        else:
            local_t = min(1.0, local_t)
            offset = slide_in_offset(local_t, 80)
        # Box
        d.rounded_rectangle([x0, y0 + offset, x0 + cw - 16, y0 + ch - 16 + offset],
                            radius=14, fill=PANEL)
        # Lettre du groupe en badge
        d.rounded_rectangle([x0 + 12, y0 + 12 + offset, x0 + 100, y0 + 60 + offset],
                            radius=8, fill=ACCENT)
        d.text((x0 + 22, y0 + 18 + offset), L, font=_load_font(38, bold=True), fill=TEXT)
        # 4 equipes en colonne (1 par ligne)
        teams = sim["group_results"][L]["standings"]
        for j, (team, _) in enumerate(teams):
            ty = y0 + 75 + j * 50 + offset
            _draw_flag(img, team, mapping_df, x0 + 110, ty, size=30)
            d.text((x0 + 145, ty + 4), team[:14], font=_load_font(24, bold=True), fill=TEXT)
    # Footer
    _draw_text_centered(d, "Demarrage des matchs...", H - 60, _load_font(28, bold=False), fill=MUTED)
    return img


def render_matchday_frame(t: float, sim: dict, mapping_df, progress: float,
                          matchday: int) -> Image.Image:
    """Affiche les resultats d'un matchday : grille 3x8 pour 24 matchs."""
    img = _gradient_bg(W, H)
    d = ImageDraw.Draw(img)
    f_title = _load_font(60, bold=True)
    f_sub = _load_font(28, bold=False)
    _draw_text_centered(d, f"MATCHDAY {matchday}", 90, f_title, fill=ACCENT)
    _draw_text_centered(d, "12 groupes en simultane  -  24 matchs", 165, f_sub, fill=MUTED)

    # Regroupe les matchs par matchday
    from video.timeline import organize_group_matchdays
    matchdays = organize_group_matchdays(sim)
    if matchday - 1 >= len(matchdays):
        return img
    md_data = matchdays[matchday - 1]
    md_progress = progress

    # 24 matchs en grille 3 colonnes x 8 rangees
    items = []
    for L, matches in md_data.items():
        for m in matches:
            items.append((L, m))
    cols = 3
    rows = 8
    margin_x = 30
    margin_y = 220
    grid_w = W - 2 * margin_x
    grid_h = H - margin_y - 80
    cw = (grid_w - 20 * (cols - 1)) // cols
    ch = (grid_h - 15 * (rows - 1)) // rows
    for i, (L, m) in enumerate(items):
        col = i % cols
        row = i // cols
        x = margin_x + col * (cw + 20)
        y = margin_y + row * (ch + 15)
        # Apparition staggered
        local_t = md_progress - i * 0.02
        if local_t < 0:
            offset = 50
        else:
            local_t = min(1.0, local_t)
            offset = slide_in_offset(local_t, 30)
        # Box
        d.rounded_rectangle([x, y + offset, x + cw, y + ch + offset], radius=10, fill=PANEL)
        # Winner indicator (colored left bar)
        winner = m["winner"]
        wcol = ACCENT if winner == "home" else (ACCENT2 if winner == "away" else MUTED)
        d.rectangle([x, y + offset, x + 6, y + ch + offset], fill=wcol)
        # Group letter badge (top-right corner)
        d.rounded_rectangle([x + cw - 50, y + 6 + offset, x + cw - 8, y + 38 + offset],
                            radius=5, fill=ACCENT)
        d.text((x + cw - 38, y + 8 + offset), L, font=_load_font(24, bold=True), fill=TEXT)
        # Team A row
        flag_size = 50
        ay = y + 12 + offset
        _draw_flag(img, m["team_a"], mapping_df, x + 14, ay, size=flag_size)
        d.text((x + 14 + flag_size + 8, ay + 14), m["team_a"][:10],
               font=_load_font(22, bold=True), fill=TEXT)
        d.text((x + cw - 64, ay + 14), str(m["score_a"]),
               font=_load_font(28, bold=True), fill=TEXT)
        # Team B row
        by = y + ch - flag_size - 12 + offset
        _draw_flag(img, m["team_b"], mapping_df, x + 14, by, size=flag_size)
        d.text((x + 14 + flag_size + 8, by + 14), m["team_b"][:10],
               font=_load_font(22, bold=True), fill=TEXT)
        d.text((x + cw - 64, by + 14), str(m["score_b"]),
               font=_load_font(28, bold=True), fill=TEXT)
    return img


def render_standings_frame(t: float, sim: dict, mapping_df, progress: float,
                            matchday: int = 3) -> Image.Image:
    """Affiche le classement final de tous les groupes."""
    img = _gradient_bg(W, H)
    d = ImageDraw.Draw(img)
    f_title = _load_font(64, bold=True)
    _draw_text_centered(d, "CLASSEMENT FINAL", 100, f_title, fill=GOLD)
    f_sub = _load_font(28, bold=False)
    _draw_text_centered(d, "Top 2 + 4 meilleurs 3emes qualifies", 175, f_sub, fill=MUTED)

    # 4 groupes par rangee, 3 rangees
    cols = 3
    rows = 4
    margin = 40
    grid_w = W - 2 * margin
    grid_h = H - 280 - 100
    cw = grid_w // cols
    ch = grid_h // rows
    letters = list(sim["group_results"].keys())[:12]
    for i, L in enumerate(letters):
        col = i % cols
        row = i // cols
        x0 = margin + col * cw + 10
        y0 = 230 + row * ch + 10
        # Staggered fade-in
        local_t = progress - i * 0.03
        if local_t < 0:
            continue
        local_t = min(1.0, local_t)
        alpha = fade_alpha(local_t)
        if alpha == 0:
            continue
        d.rounded_rectangle([x0, y0, x0 + cw - 20, y0 + ch - 20], radius=14, fill=PANEL)
        d.text((x0 + 15, y0 + 10), f"Gr. {L}", font=_load_font(30, bold=True), fill=ACCENT)
        standings = sim["group_results"][L]["standings"]
        for j, (team, stats) in enumerate(standings[:4]):
            ry = y0 + 50 + j * 60
            col_color = [GOLD, "#C0C0C0", ACCENT2, MUTED][j]
            # Numero de position
            d.text((x0 + 15, ry + 5), f"{j+1}", font=_load_font(24, bold=True), fill=col_color)
            _draw_flag(img, team, mapping_df, x0 + 45, ry, size=30)
            d.text((x0 + 80, ry + 5), team[:12], font=_load_font(22, bold=True), fill=TEXT)
            d.text((x0 + cw - 110, ry + 5), f"{stats['pts']} pts",
                   font=_load_font(22, bold=True), fill=col_color)
    return img


def render_transition_frame(t: float, sim: dict, mapping_df, progress: float) -> Image.Image:
    """Transition 'QUALIFIED TEAMS'."""
    img = _gradient_bg(W, H, top=(0, 0, 0), bottom=(0, 0, 0))
    d = ImageDraw.Draw(img)
    # Flash blanc au debut de la transition
    if progress < 0.2:
        flash = int(80 * (1 - progress / 0.2))
        d.rectangle([0, 0, W, H], fill=(flash, flash, flash))
    f_title = _load_font(96, bold=True)
    # Scale + fade
    scale = 0.7 + 0.3 * ease_out_expo(progress)
    f_title_scaled = _load_font(int(96 * scale), bold=True)
    _draw_text_centered(d, "QUALIFIED TEAMS", H // 2 - 60, f_title_scaled, fill=GOLD)
    f_sub = _load_font(40, bold=False)
    _draw_text_centered(d, "16 LEFT   |   16 RIGHT", H // 2 + 40, f_sub, fill=TEXT)
    return img


def render_bracket_reveal_frame(t: float, sim: dict, mapping_df, progress: float) -> Image.Image:
    """Affiche les 32 equipes en deux colonnes (16 vs 16)."""
    img = _gradient_bg(W, H)
    d = ImageDraw.Draw(img)
    f_title = _load_font(56, bold=True)
    _draw_text_centered(d, "TABLEAU FINAL", 80, f_title, fill=ACCENT2)
    # Recupere les 16 vainqueurs de R32 (ce sont les equipes du bracket)
    bracket = sim["bracket"]
    r32 = bracket.get("R32", [])
    # Les equipes "qualifiees" sont celles qui jouent en R32 (et les 8 3emes)
    # Pour le reveal on prend les 32 equipes du bracket (16 home + 16 away)
    teams_left = [m["team_a"] for m in r32[:8]] + [m["team_b"] for m in r32[:8]]
    teams_right = [m["team_a"] for m in r32[8:]] + [m["team_b"] for m in r32[8:]]
    if not teams_left or not teams_right:
        teams_left = [m["team_a"] for m in r32]
        teams_right = [m["team_b"] for m in r32]
    y_top = 200
    y_bot = H - 150
    n = max(len(teams_left), len(teams_right), 1)
    row_h = (y_bot - y_top) // n
    for i, team in enumerate(teams_left[:n]):
        local_t = progress - i * 0.03
        if local_t < 0:
            continue
        local_t = min(1.0, local_t)
        offset = slide_in_offset(local_t, 60)
        x = 80
        y = y_top + i * row_h + offset
        d.rounded_rectangle([x, y, x + 380, y + row_h - 6], radius=10, fill=PANEL)
        _draw_flag(img, team, mapping_df, x + 10, y + 5, size=row_h - 20)
        d.text((x + row_h + 5, y + 8), team[:14], font=_load_font(26, bold=True), fill=TEXT)
    for i, team in enumerate(teams_right[:n]):
        local_t = progress - i * 0.03 - 0.3
        if local_t < 0:
            continue
        local_t = min(1.0, local_t)
        offset = slide_in_offset(local_t, 60)
        x = W - 460
        y = y_top + i * row_h + offset
        d.rounded_rectangle([x, y, x + 380, y + row_h - 6], radius=10, fill=PANEL)
        _draw_flag(img, team, mapping_df, x + 10, y + 5, size=row_h - 20)
        d.text((x + row_h + 5, y + 8), team[:14], font=_load_font(26, bold=True), fill=TEXT)
    # Trait central "VS"
    d.line([(W // 2, y_top), (W // 2, y_bot)], fill=ACCENT, width=4)
    f_vs = _load_font(72, bold=True)
    d.text((W // 2 - 40, H // 2 - 30), "VS", font=f_vs, fill=GOLD)
    return img


def render_round_frame(t: float, sim: dict, mapping_df, progress: float,
                        stage: str) -> Image.Image:
    """Affiche un round de bracket (R32, R16, QF, SF, F) avec resultats."""
    img = _gradient_bg(W, H)
    d = ImageDraw.Draw(img)
    bracket = sim["bracket"]
    matches = bracket.get(stage, [])
    stage_labels = {
        "R32": ("ROUND OF 32", "16 equipes  -  8 matchs", 16, ACCENT),
        "R16": ("ROUND OF 16", "8 equipes  -  4 matchs", 8, ACCENT2),
        "QF": ("QUARTS DE FINALE", "4 equipes  -  2 matchs", 4, TEAL),
        "SF": ("DEMI-FINALES", "2 matchs  -  place en finale", 2, "#9b5de5"),
        "F": ("FINALE", "Le dernier match", 1, GOLD),
    }
    title, sub, n, col = stage_labels[stage]
    f_title = _load_font(72, bold=True)
    f_sub = _load_font(32, bold=False)
    _draw_text_centered(d, title, 100, f_title, fill=col)
    _draw_text_centered(d, sub, 195, f_sub, fill=MUTED)

    if not matches:
        return img
    y_top = 280
    y_bot = H - 150
    row_h = (y_bot - y_top) // max(n, 1)
    for i, m in enumerate(matches):
        # Stagger reduit (0.04) pour avoir 8 matchs en 2.5s
        local_t = progress - i * 0.04
        if local_t < 0:
            offset = 40
        else:
            local_t = min(1.0, local_t)
            offset = slide_in_offset(local_t, 40)
        y = y_top + i * row_h + offset
        x = 80
        # Box
        d.rounded_rectangle([x, y, W - 80, y + row_h - 20], radius=18, fill=PANEL)
        # Trait lateral pour le winner
        winner = m["winner"]
        wcol = ACCENT if winner == "home" else (ACCENT2 if winner == "away" else MUTED)
        d.rounded_rectangle([x, y, x + 12, y + row_h - 20], radius=4, fill=wcol)
        # Team A
        ax = x + 30
        ay = y + 18
        flag_size = max(50, row_h - 60)
        _draw_flag(img, m["team_a"], mapping_df, ax, ay, size=flag_size)
        is_a_winner = winner == "home"
        text_a_col = TEXT if is_a_winner else MUTED
        d.text((ax + flag_size + 10, ay + 4), m["team_a"][:12],
               font=_load_font(34, bold=True), fill=text_a_col)
        # Score A
        d.text((W - 130, ay + 4), str(m["score_a"]),
               font=_load_font(48, bold=True), fill=text_a_col)
        # Team B
        by = y + row_h // 2 + 8
        _draw_flag(img, m["team_b"], mapping_df, ax, by, size=flag_size)
        is_b_winner = winner == "away"
        text_b_col = TEXT if is_b_winner else MUTED
        d.text((ax + flag_size + 10, by + 4), m["team_b"][:12],
               font=_load_font(34, bold=True), fill=text_b_col)
        d.text((W - 130, by + 4), str(m["score_b"]),
               font=_load_font(48, bold=True), fill=text_b_col)
        # Tiret central entre les deux scores
        d.text((W - 158, by - 22), "-", font=_load_font(32, bold=False), fill=MUTED)
    return img


def render_champion_frame(t: float, sim: dict, mapping_df, progress: float) -> Image.Image:
    """Ecran final : confettis + champion + runner-up."""
    img = _gradient_bg(W, H, top=(20, 10, 5), bottom=(40, 25, 10))
    d = ImageDraw.Draw(img)
    f_title = _load_font(80, bold=True)
    f_champ = _load_font(120, bold=True)
    f_sub = _load_font(48, bold=False)
    champ = sim.get("champion", "France")
    runner = sim.get("runner_up", "Argentina")
    # Confettis (random)
    import random
    random.seed(int(t * 100))
    for _ in range(80):
        cx = random.randint(0, W)
        cy = int((t * 1500 + random.randint(-200, 0)) % H)
        col = random.choice([GOLD, ACCENT, ACCENT2, TEAL, GREEN, "#e76f51"])
        d.rectangle([cx, cy, cx + 12, cy + 18], fill=col)
    # Texte
    _draw_text_centered(d, "CHAMPION DU MONDE", 300, f_title, fill=GOLD)
    # Nom du champion
    champ_scale = 0.5 + 0.5 * ease_out_bounce(min(1, progress * 1.5))
    f_champ_anim = _load_font(int(140 * champ_scale), bold=True)
    # Flag + name
    flag = _get_flag(champ, mapping_df, size=200)
    if flag is not None:
        img.paste(flag, (W // 2 - 100, 500), flag)
    _draw_text_centered(d, champ.upper(), 750, f_champ_anim, fill=TEXT)
    _draw_text_centered(d, "VAINQUEUR DE LA CDM 2026", 950, f_sub, fill=GOLD)
    # Runner up
    _draw_text_centered(d, "Finaliste", 1150, _load_font(36, bold=False), fill=MUTED)
    flag_ru = _get_flag(runner, mapping_df, size=120)
    if flag_ru is not None:
        img.paste(flag_ru, (W // 2 - 60, 1220), flag_ru)
    _draw_text_centered(d, runner, 1380, _load_font(64, bold=True), fill=TEXT)
    # Bottom
    _draw_text_centered(d, "@worldcup.simulation  |  Monte Carlo 2026",
                          H - 100, _load_font(32, bold=False), fill=MUTED)
    return img


# ===========================================================================
# MAIN FRAME RENDERER
# ===========================================================================
def render_frame(t: float, sim: dict, mapping_df, state: dict) -> Image.Image:
    """Point d'entree : rend la frame selon le state."""
    phase = state.get("phase", "idle")
    if phase == "hook":
        return render_hook_frame(t, sim, mapping_df, min(1, t / 2.0))
    if phase == "intro":
        return render_intro_groups_frame(t, sim, mapping_df, min(1, (t - 2.0) / 1.5))
    if phase in ("md_intro", "md_results", "md_standings"):
        md = state.get("active_matchday", 1)
        progress = min(1.0, (t - 3.5 - (md - 1) * 2.0) / 2.0)
        return render_matchday_frame(t, sim, mapping_df, progress, md)
    if phase == "transition":
        progress = min(1.0, (t - 9.5) / 1.0)
        return render_transition_frame(t, sim, mapping_df, progress)
    if phase == "bracket_reveal":
        progress = min(1.0, (t - 10.5) / 1.5)
        return render_bracket_reveal_frame(t, sim, mapping_df, progress)
    if phase in ("round_intro", "round_results", "round_complete"):
        stage = state.get("active_round", "R32")
        # Determiner progress dans le round
        rounds_t = [("R32", 11.0, 2.5), ("R16", 13.5, 2.0), ("QF", 15.5, 1.5),
                    ("SF", 17.0, 1.5), ("F", 18.5, 1.5)]
        t0 = 0
        dur = 1
        for s, t_round, d in rounds_t:
            if s == stage:
                t0 = t_round
                dur = d
                break
        progress = min(1.0, (t - t0) / dur)
        return render_round_frame(t, sim, mapping_df, progress, stage)
    if phase == "champion":
        progress = min(1.0, (t - 20.0) / 1.5)
        return render_champion_frame(t, sim, mapping_df, progress)
    return _gradient_bg(W, H)
