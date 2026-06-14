"""
visualizations_modes.py - Visuels pour les 3 modes de simulation.

Contient :
- render_group_stage_timeline : un groupe avec ses 6 matchs + classement final
- render_all_groups_grid : grille 4x3 des 12 groupes
- render_knockout_bracket_left_right : bracket horizontal R32 -> F
- render_mode_overview : recap des 3 modes sur une image
"""

from __future__ import annotations
import os
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BG = "#0e1117"
PANEL = "#161b22"
ACCENT = "#3a86ff"
ACCENT2 = "#fb8500"
TEAL = "#2a9d8f"
RED = "#e76f51"
GREEN = "#06d6a0"
TEXT = "#e6edf3"
MUTED = "#7d8590"
GOLD = "#FFD700"


def _load_font(size, bold=False):
    candidates = [
        ("arialbd.ttf" if bold else "arial.ttf"),
        ("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _gradient_bg(w, h, top=(14, 17, 23), bottom=(22, 27, 34)):
    img = Image.new("RGB", (w, h), top)
    px = img.load()
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(top[0] + (bottom[0] - top[0]) * t)
        g = int(top[1] + (bottom[1] - top[1]) * t)
        b = int(top[2] + (bottom[2] - top[2]) * t)
        for x in range(w):
            px[x, y] = (r, g, b)
    return img


def _flag_or_emoji(team, mapping_df, size=64):
    if mapping_df is not None and not mapping_df.empty:
        row = mapping_df.loc[mapping_df["team"] == team]
        if not row.empty:
            p = row.iloc[0].get("flag_path")
            if isinstance(p, str) and os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGBA")
                    im.thumbnail((size, size), Image.LANCZOS)
                    return im
                except Exception:
                    pass
    return None


def _team_flag(canvas, team, mapping_df, x, y, size=64):
    flag = _flag_or_emoji(team, mapping_df, size=size)
    if flag is not None:
        canvas.paste(flag, (x, y), flag)
        return True
    return False


def instagram_header(canvas, title, subtitle=""):
    W, H = canvas.size
    d = ImageDraw.Draw(canvas)
    f_title = _load_font(54, bold=True)
    f_sub = _load_font(28, bold=False)
    d.text((50, 40), title, font=f_title, fill=TEXT)
    if subtitle:
        d.text((50, 110), subtitle, font=f_sub, fill=MUTED)


def instagram_footer(canvas, text="WORLD CUP SIMULATION STUDIO  |  Monte Carlo"):
    W, H = canvas.size
    d = ImageDraw.Draw(canvas)
    f = _load_font(20, bold=False)
    d.text((50, H - 50), text, font=f, fill=MUTED)


# ===========================================================================
# MODE 1 - PROBABILISTIC : vue "data" avec probas
# ===========================================================================
def render_mode_1_probabilistic(finals, mapping_df, out_path, track_team="France"):
    """Affiche les KPIs du mode probabiliste : qualif%, R32%, champion, etc."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, f"MODE 1 : PROBABILISTE",
                     f"Base sur {finals.get('n_sims', 0)} simulations Monte Carlo")
    d = ImageDraw.Draw(img)

    # Bloc 1 : KPIs de la track_team
    qualif = 100 * finals.get("qualification_probs", {}).get(track_team, 0)
    r32 = 100 * finals.get("stage_reach_probs", {}).get("R32", {}).get(track_team, 0)
    r16 = 100 * finals.get("stage_reach_probs", {}).get("R16", {}).get(track_team, 0)
    qf = 100 * finals.get("stage_reach_probs", {}).get("QF", {}).get(track_team, 0)
    champion = 100 * finals.get("champion_probs", {}).get(track_team, 0)

    f_team = _load_font(48, bold=True)
    f_lbl = _load_font(22, bold=False)
    f_pct = _load_font(72, bold=True)
    f_pct_sm = _load_font(48, bold=True)
    d.text((50, 175), track_team.upper(), font=f_team, fill=ACCENT2)
    d.text((50, 235), "Ses chances a chaque etape", font=f_lbl, fill=MUTED)

    # Barre de probabilite geante pour la qualif
    box_y = 285
    box_h = 220
    d.rounded_rectangle([50, box_y, W - 50, box_y + box_h], radius=20, fill=PANEL)
    d.text((80, box_y + 20), "QUALIFICATION GROUPES", font=_load_font(24, bold=True), fill=MUTED)
    d.text((80, box_y + 55), f"{qualif:.1f}%", font=f_pct, fill=ACCENT)
    bar_w = W - 200
    d.rounded_rectangle([80, box_y + 160, 80 + bar_w, box_y + 185], radius=12, fill="#21262d")
    if qualif > 0:
        d.rounded_rectangle([80, box_y + 160, 80 + int(bar_w * qualif / 100), box_y + 185],
                             radius=12, fill=ACCENT)

    # 4 stages en grille
    stages = [
        ("R32", r32, ACCENT2),
        ("R16", r16, TEAL),
        ("Quart (QF)", qf, ACCENT),
        ("Titre", champion, GOLD),
    ]
    sy = 545
    sw = (W - 130) // 4
    for i, (lbl, val, col) in enumerate(stages):
        x = 50 + i * (sw + 10)
        d.rounded_rectangle([x, sy, x + sw, sy + 200], radius=16, fill=PANEL)
        d.text((x + 20, sy + 25), lbl, font=_load_font(22, bold=True), fill=MUTED)
        d.text((x + 20, sy + 60), f"{val:.2f}%", font=f_pct_sm, fill=col)
        # Mini-barre
        d.rounded_rectangle([x + 20, sy + 145, x + sw - 20, sy + 165], radius=8, fill="#21262d")
        if val > 0:
            d.rounded_rectangle([x + 20, sy + 145, x + 20 + int((sw - 40) * val / 100), sy + 165],
                                radius=8, fill=col)

    # Bloc 2 : Top 5 champions
    top5 = sorted(finals.get("champion_probs", {}).items(), key=lambda x: -x[1])[:5]
    ty = 800
    d.text((50, ty), "TOP 5 CHAMPIONS", font=_load_font(26, bold=True), fill=ACCENT)
    ty += 50
    for i, (team, p) in enumerate(top5):
        row_y = ty + i * 65
        d.rounded_rectangle([50, row_y, W - 50, row_y + 55], radius=12, fill=PANEL)
        col = [ACCENT, ACCENT2, TEAL, GOLD, MUTED][i] if i < 5 else MUTED
        d.text((70, row_y + 12), f"#{i+1}", font=_load_font(24, bold=True), fill=col)
        _team_flag(img, team, mapping_df, 130, row_y + 10, size=36)
        d.text((185, row_y + 13), team[:18], font=_load_font(24, bold=True), fill=TEXT)
        d.text((W - 200, row_y + 13), f"{100*p:.2f}%", font=_load_font(24, bold=True), fill=col)

    instagram_footer(img)
    img.save(out_path, "PNG")
    return out_path


# ===========================================================================
# MODE 2 - MOST LIKELY : groupe + bracket detailles
# ===========================================================================
def render_mode_2_group_stage(most_likely, mapping_df, out_path, focus_group=None):
    """Affiche un ou tous les groupes du most-probable tournament.

    Args:
        most_likely: sortie de build_most_probable()
        focus_group: lettre du groupe a afficher (None = tous en grille 4x3)
    """
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    if focus_group:
        info = most_likely["group_results"][focus_group]
        instagram_header(img, f"GROUPE {focus_group}",
                         "Parcours le plus probable (mode Poisson modal)")
        render_single_group(img, focus_group, info, mapping_df, x_off=50, y_off=180,
                            width=W - 100, height=H - 280)
    else:
        instagram_header(img, "PHASE DE GROUPES",
                         "Most Likely - argmax par groupe")
        # Grille 4x3
        cols = 3
        rows = 4
        cw = (W - 80) // cols
        ch = (H - 240) // rows
        letters = list(most_likely["group_results"].keys())
        for idx, L in enumerate(letters):
            c, r = idx % cols, idx // cols
            x0, y0 = 40 + c * cw, 170 + r * ch
            info = most_likely["group_results"][L]
            render_single_group_compact(img, L, info, mapping_df, x0, y0, cw - 20, ch - 20)
    instagram_footer(img)
    img.save(out_path, "PNG")
    return out_path


def render_single_group(canvas, letter, info, mapping_df, x_off, y_off, width, height):
    """Affiche un groupe complet : 6 matchs + classement final."""
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([x_off, y_off, x_off + width, y_off + height], radius=18, fill=PANEL)
    f_grp = _load_font(38, bold=True)
    d.text((x_off + 20, y_off + 15), f"GROUPE {letter}", font=f_grp, fill=ACCENT)

    # Classement a droite
    standings = info["standings"]
    sx = x_off + width - 350
    sy = y_off + 80
    f_team = _load_font(22, bold=True)
    f_pts = _load_font(22, bold=True)
    f_lbl = _load_font(18, bold=False)
    d.text((sx, sy - 30), "CLASSEMENT", font=_load_font(20, bold=True), fill=MUTED)
    for i, (team, stats) in enumerate(standings):
        ry = sy + i * 50
        col = [GOLD, "#C0C0C0", ACCENT2, MUTED][i]
        d.text((sx, ry + 5), f"{i+1}.", font=_load_font(20, bold=True), fill=col)
        _team_flag(canvas, team, mapping_df, sx + 30, ry, size=28)
        d.text((sx + 70, ry + 3), team[:14], font=f_team, fill=TEXT)
        d.text((sx + 240, ry + 3), f"{stats['pts']} pts", font=f_pts, fill=col)
        d.text((sx + 320, ry + 5), f"GD {stats['gf']-stats['ga']:+d}", font=f_lbl, fill=MUTED)

    # Matchs a gauche (6 par groupe, 2 colonnes x 3 rangees)
    matches = info["matches"]
    mx = x_off + 20
    my = y_off + 80
    match_w = 280
    match_h = 60
    f_m_team = _load_font(18, bold=True)
    f_m_score = _load_font(20, bold=True)
    for i, m in enumerate(matches):
        col_i = i % 2
        row_i = i // 2
        x = mx + col_i * (match_w + 10)
        y = my + row_i * (match_h + 10)
        d.rounded_rectangle([x, y, x + match_w, y + match_h], radius=8, fill="#0e1117")
        # ligne team A
        _team_flag(canvas, m["team_a"], mapping_df, x + 5, y + 5, size=24)
        d.text((x + 35, y + 6), m["team_a"][:14], font=f_m_team, fill=TEXT)
        d.text((x + match_w - 30, y + 6), str(m["score_a"]), font=f_m_score, fill=TEXT)
        # ligne team B
        _team_flag(canvas, m["team_b"], mapping_df, x + 5, y + 32, size=24)
        d.text((x + 35, y + 33), m["team_b"][:14], font=f_m_team, fill=TEXT)
        d.text((x + match_w - 30, y + 33), str(m["score_b"]), font=f_m_score, fill=TEXT)
        # indicateur winner
        wcol = ACCENT if m["winner"] == "home" else (ACCENT2 if m["winner"] == "away" else MUTED)
        d.rectangle([x, y, x + 3, y + match_h], fill=wcol)


def render_single_group_compact(canvas, letter, info, mapping_df, x_off, y_off, width, height):
    """Version compacte pour grille 4x3 : classement + petit recap."""
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([x_off, y_off, x_off + width, y_off + height], radius=14, fill=PANEL)
    d.text((x_off + 15, y_off + 10), f"Groupe {letter}", font=_load_font(24, bold=True), fill=ACCENT)
    standings = info["standings"]
    f_team = _load_font(18, bold=True)
    f_pts = _load_font(18, bold=True)
    for i, (team, stats) in enumerate(standings[:4]):
        ry = y_off + 55 + i * 45
        col = [GOLD, "#C0C0C0", ACCENT2, MUTED][i]
        d.text((x_off + 15, ry), f"{i+1}.", font=_load_font(18, bold=True), fill=col)
        _team_flag(canvas, team, mapping_df, x_off + 45, ry - 2, size=24)
        d.text((x_off + 80, ry + 2), team[:14], font=f_team, fill=TEXT)
        d.text((x_off + width - 50, ry + 2), f"{stats['pts']}", font=f_pts, fill=col)


# ===========================================================================
# MODE 3 - VARIANCE : une sim aleatoire avec son groupe + bracket
# ===========================================================================
def render_mode_3_variance(sim, mapping_df, out_path, mode_label="Random Scenario",
                            track_team=None, track_group_letter=None):
    """Affiche une simulation complete : groupe (si track_team) + bracket."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, f"MODE 3 : {mode_label.upper()}",
                     f"Champion: {sim.get('champion', '?')}")
    d = ImageDraw.Draw(img)

    # Section 1 : groupe de la track_team (si specifiee)
    y_cur = 180
    if track_team and track_group_letter:
        info = sim["group_results"][track_group_letter]
        d.text((50, y_cur), f"GROUPE {track_group_letter} - parcours de {track_team}",
               font=_load_font(24, bold=True), fill=ACCENT)
        y_cur += 40
        render_single_group(img, track_group_letter, info, mapping_df,
                            x_off=50, y_off=y_cur, width=W - 100, height=300)
        y_cur += 320

    # Section 2 : bracket knockout (R32 -> F) en mode left/right
    d.text((50, y_cur), "PHASE FINALE", font=_load_font(24, bold=True), fill=ACCENT)
    y_cur += 40
    render_knockout_bracket_compact(img, sim["bracket"], mapping_df,
                                     x_off=50, y_off=y_cur, width=W - 100, height=H - y_cur - 80)

    instagram_footer(img)
    img.save(out_path, "PNG")
    return out_path


# ===========================================================================
# KNOCKOUT BRACKET - left vs right style
# ===========================================================================
def render_knockout_bracket_left_right(bracket, mapping_df, out_path,
                                        title="BRACKET - R32 -> FINALE",
                                        track_team=None, highlight_team=None):
    """Bracket knockout horizontal : R32 a gauche -> Finale a droite.

    Affiche 16 matchs R32, puis 8 R16, 4 QF, 2 SF, 1 F.
    """
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, title, "Mode 2/3 - parcours phase finale")
    d = ImageDraw.Draw(img)

    # Layout : 5 colonnes (R32, R16, QF, SF, F)
    stages = [
        ("R32", "Round of 32", 16, ACCENT),
        ("R16", "Round of 16", 8, ACCENT2),
        ("QF", "Quart de finale", 4, TEAL),
        ("SF", "Demi-finale", 2, "#9b5de5"),
        ("F", "FINALE", 1, GOLD),
    ]
    margin_x = 30
    margin_y = 200
    avail_w = W - 2 * margin_x
    avail_h = H - margin_y - 80
    col_w = avail_w // 5
    match_h = 60
    match_gap = 8
    f_team = _load_font(13, bold=True)
    f_score = _load_font(14, bold=True)
    f_stage = _load_font(20, bold=True)
    f_label = _load_font(14, bold=False)

    for ci, (stage_code, stage_label, n_matches, col) in enumerate(stages):
        x_col = margin_x + ci * col_w
        # Label de la colonne
        d.text((x_col + 10, margin_y - 35), stage_code, font=f_stage, fill=col)
        d.text((x_col + 10, margin_y - 12), stage_label, font=f_label, fill=MUTED)
        # Matchs de cette colonne
        matches = bracket.get(stage_code, [])
        # Hauteur totale disponible / nb matchs
        total_h = avail_h
        step = total_h // max(n_matches, 1)
        for i in range(n_matches):
            if i >= len(matches):
                break
            m = matches[i]
            y_center = margin_y + step * i + step // 2
            y = y_center - match_h // 2
            # Couleur de fond selon le winner
            winner = m["team_a"] if m["winner"] == "home" else m["team_b"]
            is_highlight = (highlight_team and (highlight_team == m["team_a"] or highlight_team == m["team_b"]))
            is_track = (track_team and (track_team == m["team_a"] or track_team == m["team_b"]))
            if is_track:
                bg = "#3a1a1a"
            elif is_highlight:
                bg = "#1a3a3a"
            else:
                bg = PANEL
            d.rounded_rectangle([x_col + 5, y, x_col + col_w - 5, y + match_h],
                                radius=6, fill=bg)
            # team A
            is_a_winner = m["winner"] == "home"
            text_a_col = TEXT if is_a_winner else MUTED
            _team_flag(img, m["team_a"], mapping_df, x_col + 10, y + 4, size=20)
            d.text((x_col + 35, y + 6), m["team_a"][:10], font=f_team, fill=text_a_col)
            d.text((x_col + col_w - 30, y + 6), str(m["score_a"]), font=f_score, fill=text_a_col)
            # team B
            is_b_winner = m["winner"] == "away"
            text_b_col = TEXT if is_b_winner else MUTED
            _team_flag(img, m["team_b"], mapping_df, x_col + 10, y + 30, size=20)
            d.text((x_col + 35, y + 32), m["team_b"][:10], font=f_team, fill=text_b_col)
            d.text((x_col + col_w - 30, y + 32), str(m["score_b"]), font=f_score, fill=text_b_col)
            # Trait lateral couleur du winner
            wcol = ACCENT if m["winner"] == "home" else ACCENT2
            d.rectangle([x_col + 5, y, x_col + 8, y + match_h], fill=wcol)

    # Champion badge
    if bracket.get("F"):
        champ = bracket["F"][0]
        winner = champ["team_a"] if champ["winner"] == "home" else champ["team_b"]
        d.rounded_rectangle([margin_x, H - 100, W - margin_x, H - 40], radius=12, fill=GOLD)
        d.text((margin_x + 20, H - 90), f"CHAMPION : {winner}", font=_load_font(30, bold=True), fill=(0, 0, 0))

    instagram_footer(img)
    img.save(out_path, "PNG")
    return out_path


def render_knockout_bracket_compact(canvas, bracket, mapping_df, x_off, y_off, width, height):
    """Version compacte du bracket pour integration dans d'autres visuels."""
    d = ImageDraw.Draw(canvas)
    stages = [
        ("R32", 16, ACCENT),
        ("R16", 8, ACCENT2),
        ("QF", 4, TEAL),
        ("SF", 2, "#9b5de5"),
        ("F", 1, GOLD),
    ]
    avail_w = width
    avail_h = height
    col_w = avail_w // 5
    match_h = 50
    f_team = _load_font(10, bold=True)
    f_score = _load_font(12, bold=True)
    for ci, (stage_code, n_matches, col) in enumerate(stages):
        x_col = x_off + ci * col_w
        d.text((x_col + 5, y_off - 20), stage_code, font=_load_font(16, bold=True), fill=col)
        matches = bracket.get(stage_code, [])
        step = avail_h // max(n_matches, 1)
        for i in range(n_matches):
            if i >= len(matches):
                break
            m = matches[i]
            y_center = y_off + step * i + step // 2
            y = y_center - match_h // 2
            d.rounded_rectangle([x_col, y, x_col + col_w - 5, y + match_h], radius=4, fill=PANEL)
            is_a_winner = m["winner"] == "home"
            is_b_winner = m["winner"] == "away"
            text_a = TEXT if is_a_winner else MUTED
            text_b = TEXT if is_b_winner else MUTED
            _team_flag(canvas, m["team_a"], mapping_df, x_col + 3, y + 2, size=14)
            d.text((x_col + 20, y + 3), m["team_a"][:6], font=f_team, fill=text_a)
            d.text((x_col + col_w - 18, y + 3), str(m["score_a"]), font=f_score, fill=text_a)
            _team_flag(canvas, m["team_b"], mapping_df, x_col + 3, y + 27, size=14)
            d.text((x_col + 20, y + 28), m["team_b"][:6], font=f_team, fill=text_b)
            d.text((x_col + col_w - 18, y + 28), str(m["score_b"]), font=f_score, fill=text_b)
            wcol = ACCENT if m["winner"] == "home" else ACCENT2
            d.rectangle([x_col, y, x_col + 3, y + match_h], fill=wcol)


# ===========================================================================
# OVERVIEW : image combinant les 3 modes
# ===========================================================================
def render_three_modes_overview(finals, most_likely, variance_sim, mapping_df, out_path,
                                  track_team="France"):
    """Image combinant les 3 modes : 1 col par mode."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "3 MODES DE SIMULATION",
                     f"France en CDM 2026 - {finals.get('n_sims', 0)} simulations")
    d = ImageDraw.Draw(img)

    col_w = (W - 80) // 3
    col_y = 180
    col_h = H - 280

    modes = [
        ("MODE 1", "PROBABILISTE", ACCENT, "100 000 simulations"),
        ("MODE 2", "MOST LIKELY", ACCENT2, "Argmax par groupe"),
        ("MODE 3", "VARIANCE", TEAL, "Une sim reelle au hasard"),
    ]
    for i, (code, name, col, desc) in enumerate(modes):
        x = 30 + i * (col_w + 10)
        d.rounded_rectangle([x, col_y, x + col_w, col_y + col_h], radius=18, fill=PANEL)
        # Header
        d.text((x + 15, col_y + 15), code, font=_load_font(20, bold=False), fill=MUTED)
        d.text((x + 15, col_y + 40), name, font=_load_font(28, bold=True), fill=col)
        d.text((x + 15, col_y + 80), desc, font=_load_font(14, bold=False), fill=MUTED)
        d.line([(x + 15, col_y + 110), (x + col_w - 15, col_y + 110)], fill=col, width=2)
        # Contenu par mode
        if i == 0:  # Mode 1 : probabilites
            qualif = 100 * finals.get("qualification_probs", {}).get(track_team, 0)
            r32 = 100 * finals.get("stage_reach_probs", {}).get("R32", {}).get(track_team, 0)
            champion = 100 * finals.get("champion_probs", {}).get(track_team, 0)
            f_kpi = _load_font(32, bold=True)
            f_lbl = _load_font(16, bold=False)
            kpis = [("Qualif", qualif, ACCENT), ("R32", r32, ACCENT2), ("Titre", champion, GOLD)]
            for j, (lbl, val, c) in enumerate(kpis):
                ky = col_y + 140 + j * 110
                d.text((x + 15, ky), lbl, font=f_lbl, fill=MUTED)
                d.text((x + 15, ky + 25), f"{val:.2f}%", font=f_kpi, fill=c)
                # Top 3 champions en bas
            top3 = sorted(finals.get("champion_probs", {}).items(), key=lambda x: -x[1])[:3]
            d.text((x + 15, col_y + 480), "TOP CHAMPIONS", font=_load_font(14, bold=True), fill=MUTED)
            for j, (t, p) in enumerate(top3):
                ty = col_y + 510 + j * 35
                d.text((x + 15, ty), f"{t[:12]}", font=_load_font(16, bold=True), fill=TEXT)
                d.text((x + col_w - 80, ty), f"{100*p:.1f}%", font=_load_font(16, bold=True), fill=col)
        elif i == 1:  # Mode 2 : most likely
            champ = most_likely.get("champion", "?")
            d.text((x + 15, col_y + 140), "CHAMPION", font=_load_font(16, bold=False), fill=MUTED)
            d.text((x + 15, col_y + 170), champ[:14], font=_load_font(28, bold=True), fill=GOLD)
            # France dans le bracket ?
            in_bracket = any(
                track_team in (m["team_a"], m["team_b"])
                for stage in most_likely["bracket"]
                for m in most_likely["bracket"][stage]
            )
            d.text((x + 15, col_y + 230), f"{track_team} qualifie :", font=_load_font(16, bold=False), fill=MUTED)
            d.text((x + 15, col_y + 255), "OUI" if in_bracket else "NON", font=_load_font(28, bold=True),
                   fill=GREEN if in_bracket else RED)
            # Position dans le groupe
            for L, info in most_likely["group_results"].items():
                for pos, (t, _) in enumerate(info["standings"]):
                    if t == track_team:
                        d.text((x + 15, col_y + 320), f"Groupe {L}", font=_load_font(18, bold=True), fill=TEXT)
                        d.text((x + 15, col_y + 350), f"Position : {pos+1}{'er' if pos==0 else 'e'}",
                               font=_load_font(22, bold=True), fill=ACCENT2)
                        stats = info["standings"][pos][1]
                        d.text((x + 15, col_y + 390), f"{stats['pts']} pts  GD {stats['gf']-stats['ga']:+d}",
                               font=_load_font(18, bold=False), fill=MUTED)
                        break
                else:
                    continue
                break
        else:  # Mode 3 : variance
            if variance_sim:
                champ = variance_sim.get("champion", "?")
                d.text((x + 15, col_y + 140), "CHAMPION", font=_load_font(16, bold=False), fill=MUTED)
                d.text((x + 15, col_y + 170), champ[:14], font=_load_font(28, bold=True), fill=GOLD)
                in_bracket = any(
                    track_team in (m["team_a"], m["team_b"])
                    for stage in variance_sim["bracket"]
                    for m in variance_sim["bracket"][stage]
                )
                d.text((x + 15, col_y + 230), f"{track_team} qualifie :", font=_load_font(16, bold=False), fill=MUTED)
                d.text((x + 15, col_y + 255), "OUI" if in_bracket else "NON", font=_load_font(28, bold=True),
                       fill=GREEN if in_bracket else RED)
                # Stade atteint
                from simulation.tournament_engine import STAGE_ORDER
                reached = "Groupes"
                for stage in STAGE_ORDER:
                    for m in variance_sim["bracket"].get(stage, []):
                        if track_team in (m["team_a"], m["team_b"]):
                            won = (m["winner"] == "home" and m["team_a"] == track_team) or \
                                  (m["winner"] == "away" and m["team_b"] == track_team)
                            if won:
                                reached = stage
                d.text((x + 15, col_y + 320), f"Atteint : {reached}", font=_load_font(18, bold=True), fill=TEXT)

    instagram_footer(img)
    img.save(out_path, "PNG")
    return out_path
