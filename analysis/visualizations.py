"""
visualizations.py
- Charts Plotly interactifs (pour Streamlit)
- Images Instagram 1080x1350 (PIL) avec drapeaux
"""

from __future__ import annotations
import os
import math
import numpy as np
import pandas as pd

import plotly.graph_objects as go
import plotly.express as px

from PIL import Image, ImageDraw, ImageFont, ImageFilter


# Palette SaaS sombre
BG = "#0e1117"
PANEL = "#161b22"
ACCENT = "#3a86ff"
ACCENT2 = "#fb8500"
TEAL = "#2a9d8f"
RED = "#e76f51"
TEXT = "#e6edf3"
MUTED = "#7d8590"


# ---------------------------------------------------------------------------
# PLOTLY
# ---------------------------------------------------------------------------
def strength_barh(strengths, top_n=15):
    s = strengths.head(top_n).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=s["team"], x=s["attack"], orientation="h",
        name="Attack", marker_color=ACCENT,
    ))
    fig.add_trace(go.Bar(
        y=s["team"], x=1 / s["defense"], orientation="h",
        name="Defense (1/def)", marker_color=ACCENT2,
    ))
    fig.update_layout(
        barmode="group", template="plotly_dark",
        title=f"Top {top_n} - Force d'attaque et defense",
        xaxis_title="Valeur", yaxis_title="",
        height=500, paper_bgcolor=BG, plot_bgcolor=PANEL,
    )
    return fig


def champion_pie(results):
    if "champion_counts" in results:
        cs = dict(results["champion_counts"])
    else:
        n = max(1, results.get("n_sims", 1))
        cs = {t: p * n for t, p in results.get("champion_probs", {}).items()}
    top = sorted(cs.items(), key=lambda x: -x[1])[:8]
    top_names = [t for t, _ in top]
    top_vals = [v for _, v in top]
    other = sum(v for t, v in cs.items() if t not in top_names)
    labels = top_names + (["Autres"] if other > 0 else [])
    values = top_vals + ([other] if other > 0 else [])
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=0.55,
        textinfo="label+percent",
    )])
    fig.update_layout(
        template="plotly_dark",
        title="Probabilite d'etre champion",
        paper_bgcolor=BG, height=450,
    )
    return fig


def tunisia_funnel(tun_summary):
    stages = ["group", "R32", "R16", "QF", "SF", "F", "WINNER"]
    labels = ["Qualif", "R32", "R16", "QF", "SF", "Finale", "Titre"]
    keys = ["pct_qualification", "pct_R32", "pct_R16", "pct_QF", "pct_SF", "pct_F", "pct_champion"]
    values = [tun_summary.get(k, 0) for k in keys]
    fig = go.Figure(go.Funnel(
        y=labels, x=values,
        textinfo="value+percent initial",
        marker={"color": [ACCENT, ACCENT2, TEAL, ACCENT, ACCENT2, TEAL, RED]},
    ))
    fig.update_layout(
        template="plotly_dark",
        title=f"Parcours {tun_summary.get('team', 'Tunisia')} (Monte Carlo)",
        paper_bgcolor=BG, height=450,
    )
    return fig


def qualification_barh(finals, top_n=24, mapping_df=None):
    """Probabilite de qualification par equipe (top N)."""
    qp = finals["qualification_probs"]
    items = sorted(qp.items(), key=lambda x: -x[1])[:top_n]
    items = items[::-1]
    teams = [t for t, _ in items]
    probs = [100.0 * p for _, p in items]
    fig = go.Figure(go.Bar(
        x=probs, y=teams, orientation="h",
        marker=dict(color=probs, colorscale=[[0, MUTED], [0.5, ACCENT2], [1.0, ACCENT]],
                    cmin=0, cmax=100),
        text=[f"{p:.1f}%" for p in probs], textposition="outside",
    ))
    fig.update_layout(
        template="plotly_dark",
        title=f"Probabilite de qualification (top {top_n})",
        xaxis_title="% qualification", yaxis_title="",
        paper_bgcolor=BG, plot_bgcolor=PANEL, height=600,
    )
    return fig


def win_probability_histogram(finals, bin_size=2):
    """Histogramme des probabilites de titre."""
    probs = [100.0 * p for p in finals["champion_probs"].values()]
    if not probs:
        return go.Figure()
    fig = go.Figure(go.Histogram(
        x=probs, xbins=dict(start=0, end=max(probs) + bin_size, size=bin_size),
        marker_color=ACCENT, nbinsx=30,
    ))
    fig.update_layout(
        template="plotly_dark",
        title="Distribution des probas de titre",
        xaxis_title="P(champion) en %", yaxis_title="Nb equipes",
        paper_bgcolor=BG, plot_bgcolor=PANEL, height=400,
    )
    return fig


def stage_distribution(finals, top_n=10):
    """Stacked bar des probas d'atteindre chaque stade par equipe (top N)."""
    teams_all = sorted(finals["champion_probs"].keys(),
                       key=lambda t: -finals["champion_probs"][t])[:top_n]
    stages = ["R32", "R16", "QF", "SF", "F", "WINNER"]
    palette = [ACCENT, ACCENT2, TEAL, "#9b5de5", "#f15bb5", RED]
    fig = go.Figure()
    for i, st in enumerate(stages):
        vals = [100.0 * finals["stage_reach_probs"].get(st, {}).get(t, 0) for t in teams_all]
        fig.add_trace(go.Bar(name=st, y=teams_all, x=vals, orientation="h",
                             marker_color=palette[i]))
    fig.update_layout(
        barmode="stack", template="plotly_dark",
        title=f"Distribution des stades atteints (top {top_n})",
        xaxis_title="%", yaxis_title="",
        paper_bgcolor=BG, plot_bgcolor=PANEL, height=500,
    )
    return fig


def group_heatmap(group_results, n_sims_label=""):
    """Heatmap des points moyens par equipe dans son groupe (1 sim)."""
    letters = list(group_results.keys())
    teams = []
    matrix = []
    for L in letters:
        for team, stats in group_results[L]["standings"]:
            teams.append(f"{L}-{team[:14]}")
            matrix.append([
                stats["pts"], stats["gf"] - stats["ga"],
                stats["w"], stats["d"], stats["l"],
            ])
    df = pd.DataFrame(matrix, columns=["Pts", "GD", "W", "D", "L"], index=teams)
    fig = px.imshow(
        df, color_continuous_scale=["#0e1117", ACCENT, ACCENT2, RED],
        aspect="auto",
    )
    fig.update_layout(
        template="plotly_dark", title="Phase de groupes (1 simulation exemple)",
        paper_bgcolor=BG, height=700,
    )
    return fig


def bracket_sankey(bracket):
    """Sankey d'un bracket : equipes -> tours successifs."""
    nodes = []
    node_idx = {}
    def nid(name):
        if name not in node_idx:
            node_idx[name] = len(nodes)
            nodes.append(name)
        return node_idx[name]
    sources, targets, values, labels = [], [], [], []
    for stage, matches in bracket.items():
        for m in matches:
            w = m["team_a"] if m["winner"] == "home" else m["team_b"]
            l = m["team_b"] if m["winner"] == "home" else m["team_a"]
            sources.append(nid(m["team_a"]))
            targets.append(nid(m["team_b"]))
            values.append(1)
            labels.append(f"{m['team_a']} {m['score_a']}-{m['score_b']} {m['team_b']}")
            # perdant -> sink 'elimine'
            sink = f"elim_{stage}"
            sources.append(nid(l))
            targets.append(nid(sink))
            values.append(1)
    fig = go.Figure(data=[go.Sankey(
        node=dict(label=nodes, pad=15, thickness=15,
                  color=[ACCENT if "elim" not in n else MUTED for n in nodes]),
        link=dict(source=sources, target=targets, value=values, label=labels),
    )])
    fig.update_layout(
        template="plotly_dark", title="Bracket d'une simulation",
        paper_bgcolor=BG, height=700,
    )
    return fig


# ---------------------------------------------------------------------------
# INSTAGRAM (1080x1350) - PIL
# ---------------------------------------------------------------------------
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
    # fallback: emoji rendered via unicode
    return None


def _pill(canvas, xy, wh, color, radius=20):
    x, y = xy
    w, h = wh
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=color)
    return canvas


def _text_in_pill(canvas, text, xy, wh, font, color=(255, 255, 255)):
    x, y = xy
    w, h = wh
    d = ImageDraw.Draw(canvas)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text((x + (w - tw) / 2 - bbox[0], y + (h - th) / 2 - bbox[1]),
           text, font=font, fill=color)


def _team_flag(canvas, team, mapping_df, x, y, size=64):
    flag = _flag_or_emoji(team, mapping_df, size=size)
    if flag is not None:
        canvas.paste(flag, (x, y), flag)
        return True
    # fallback emoji via draw
    row = mapping_df.loc[mapping_df["team"] == team] if mapping_df is not None else None
    emoji = row.iloc[0]["emoji"] if row is not None and not row.empty else "?"
    d = ImageDraw.Draw(canvas)
    f = _load_font(int(size * 0.7))
    d.text((x + 4, y), emoji, font=f, embedded_color=True)
    return True


def instagram_header(canvas, title, subtitle=""):
    W, H = canvas.size
    d = ImageDraw.Draw(canvas)
    f_title = _load_font(64, bold=True)
    f_sub = _load_font(34, bold=False)
    d.text((60, 50), title, font=f_title, fill=TEXT)
    if subtitle:
        d.text((60, 130), subtitle, font=f_sub, fill=MUTED)


def instagram_footer(canvas, text="WORLD CUP SIMULATION STUDIO  |  Monte Carlo"):
    W, H = canvas.size
    d = ImageDraw.Draw(canvas)
    f = _load_font(22, bold=False)
    d.text((60, H - 60), text, font=f, fill=MUTED)


def render_strength_ranking(strengths, mapping_df, out_path, top_n=15):
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "FORCE DES EQUIPES", f"Top {top_n} - attack vs defense")
    s = strengths.head(top_n)
    f_team = _load_font(26, bold=True)
    f_num = _load_font(20, bold=False)
    bar_x0, bar_x1 = 260, 920
    y = 220
    for _, row in s.iterrows():
        team = row["team"]
        _team_flag(img, team, mapping_df, 60, y, size=50)
        d = ImageDraw.Draw(img)
        d.text((130, y + 12), team[:18], font=f_team, fill=TEXT)
        att_pct = min(1.0, row["attack"] / 4.0)
        def_pct = min(1.0, (1.0 / row["defense"]) / 4.0)
        att_w = int((bar_x1 - bar_x0) * att_pct)
        def_w = int((bar_x1 - bar_x0) * def_pct)
        d.rectangle([bar_x0, y + 14, bar_x0 + att_w, y + 26], fill=ACCENT)
        d.rectangle([bar_x0, y + 30, bar_x0 + def_w, y + 42], fill=ACCENT2)
        d.text((bar_x0 + att_w + 6, y + 5), f"atk {row['attack']:.2f}", font=f_num, fill=ACCENT)
        d.text((bar_x0 + def_w + 6, y + 24), f"def {row['defense']:.2f}", font=f_num, fill=ACCENT2)
        y += 68
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_champion_pie(results, mapping_df, out_path, top_n=8):
    """Champion probabilities pie (new format : champion_probs)."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    # Compat ancien format (champion_counts) et nouveau (champion_probs)
    if "champion_counts" in results:
        cs = {t: c for t, c in results["champion_counts"].items()}
    else:
        n_total = max(1, results.get("n_sims", 1))
        cs = {t: p * n_total for t, p in results.get("champion_probs", {}).items()}
    top = sorted(cs.items(), key=lambda x: -x[1])[:top_n]
    n = results["n_sims"]
    instagram_header(img, "PROBABILITE D'ETRE CHAMPION", f"{n} simulations Monte Carlo")
    # pie dessine a la main (approximation par bandes)
    cx, cy, R = 540, 700, 280
    d = ImageDraw.Draw(img)
    total = sum(v for _, v in top)
    other = sum(v for t, v in cs.items() if t not in {t for t, _ in top})
    palette = [ACCENT, ACCENT2, TEAL, RED, "#9b5de5", "#f15bb5", "#00bbf9", "#fee440"]
    start = -90
    items = top + ([("Autres", other)] if other > 0 else [])
    for i, (team, val) in enumerate(items):
        sweep = 360 * val / max(1e-9, sum(v for _, v in items))
        end = start + sweep
        d.pieslice([cx - R, cy - R, cx + R, cy + R], start, end,
                   fill=palette[i % len(palette)])
        # etiquette
        ang = math.radians((start + end) / 2)
        lx = cx + int(R * 0.65 * math.cos(ang))
        ly = cy + int(R * 0.65 * math.sin(ang))
        d.text((lx - 40, ly - 12), f"{100 * val / n:.1f}%", font=_load_font(20, bold=True), fill=(0, 0, 0))
        start = end
    # legende avec drapeaux en bas
    y0 = 1050
    cols = 4
    cw = (W - 120) // cols
    f_team = _load_font(22, bold=True)
    f_pct = _load_font(20, bold=False)
    for i, (team, val) in enumerate(items):
        col, row = i % cols, i // cols
        x = 60 + col * cw
        y = y0 + row * 90
        _team_flag(img, team, mapping_df, x, y, size=48)
        d.text((x + 64, y + 4), team[:16], font=f_team, fill=TEXT)
        d.text((x + 64, y + 32), f"{100 * val / n:.2f}%", font=f_pct, fill=palette[i % len(palette)])
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_tunisia_journey(tun_summary, mapping_df, out_path):
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    team = tun_summary.get("team", "Tunisia")
    instagram_header(img, f"PARCOURS {team.upper()}", "Distribution sur N simulations")
    stages = [
        ("R32", "Atteint R32", tun_summary.get("pct_R32", 0)),
        ("R16", "Atteint R16", tun_summary.get("pct_R16", 0)),
        ("QF", "Quart", tun_summary.get("pct_QF", 0)),
        ("SF", "Demi", tun_summary.get("pct_SF", 0)),
        ("F", "Finale", tun_summary.get("pct_F", 0)),
        ("WINNER", "CHAMPION", tun_summary.get("pct_champion", 0)),
    ]
    palette = [ACCENT, ACCENT2, TEAL, ACCENT, ACCENT2, RED]
    f_lab = _load_font(32, bold=True)
    f_pct = _load_font(26, bold=False)
    f_team = _load_font(40, bold=True)
    f_note = _load_font(24, bold=False)
    d = ImageDraw.Draw(img)
    d.text((60, 195), team, font=f_team, fill=ACCENT2)
    pct_group_out = 100 - tun_summary.get("pct_R32", 0)
    d.text((60, 250), f"Elimine en groupes: {pct_group_out:.1f}%",
           font=f_note, fill=MUTED)
    # 6 slots de hauteur fixe avec barre proportionnelle
    slot_h = 130
    y0 = 310
    for i, (code, label, pct) in enumerate(stages):
        y = y0 + i * slot_h
        # fond gris pour le slot
        d.rounded_rectangle([60, y, W - 60, y + slot_h - 15], radius=15, fill=PANEL)
        # barre de progression (largeur proportionnelle)
        bar_max = W - 200
        bar_w = max(8, int(bar_max * pct / 100))
        col = palette[i % len(palette)]
        d.rounded_rectangle([80, y + 30, 80 + bar_w, y + 75], radius=10, fill=col)
        # label et pourcentage
        d.text((80, y + 5), label, font=f_lab, fill=TEXT)
        d.text((W - 220, y + 25), f"{pct:.1f}%", font=f_pct, fill=col)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_bracket(sim, mapping_df, out_path):
    """Bracket vertical 1080x1350 d'une simulation."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "BRACKET D'UNE SIMULATION", "R32 -> Finale")
    bracket = sim["bracket"]
    d = ImageDraw.Draw(img)
    f_team = _load_font(18, bold=True)
    f_score = _load_font(18, bold=False)
    # positions verticales
    stages = ["R32", "R16", "QF", "SF", "F"]
    n_per_stage = {"R32": 16, "R16": 8, "QF": 4, "SF": 2, "F": 1}
    col_x = {s: 60 + i * 220 for i, s in enumerate(stages)}
    y0, y1 = 220, 1240
    # match positions
    for stage in stages:
        n = n_per_stage[stage]
        step = (y1 - y0) / n
        ms = bracket[stage]
        for i, m in enumerate(ms):
            y = int(y0 + step * i + step / 2)
            w, h = 200, 50
            d.rounded_rectangle([col_x[stage], y - h // 2, col_x[stage] + w, y + h // 2],
                                radius=10, fill=PANEL)
            # ligne equipe A
            _team_flag(img, m["team_a"], mapping_df, col_x[stage] + 5, y - h // 2 + 5, size=36)
            d.text((col_x[stage] + 50, y - 22), m["team_a"][:14], font=f_team, fill=TEXT)
            d.text((col_x[stage] + w - 25, y - 22), str(m["score_a"]), font=f_score, fill=TEXT)
            # ligne equipe B
            _team_flag(img, m["team_b"], mapping_df, col_x[stage] + 5, y + 5, size=36)
            d.text((col_x[stage] + 50, y + 8), m["team_b"][:14], font=f_team, fill=TEXT)
            d.text((col_x[stage] + w - 25, y + 8), str(m["score_b"]), font=f_score, fill=TEXT)
            # couleur du winner
            wcol = ACCENT if m["winner"] == "home" else ACCENT2
            d.rectangle([col_x[stage], y - h // 2, col_x[stage] + 4, y + h // 2], fill=wcol)
    # champion
    champ = sim.get("champion", "")
    if champ:
        f = _load_font(34, bold=True)
        d.text((60, H - 100), f"CHAMPION: {champ}", font=f, fill=RED)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_top_upsets(upsets_df, mapping_df, out_path, top_n=5):
    """Affiche les upsets. Accepte :
    - DataFrame classique {winner, loser, stage, count} (legacy)
    - DataFrame chaos {stage, winner, loser, p_winner} (nouveau)
    """
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "TOP UPSETS", "Matchs les plus improbables gagnes")
    if upsets_df is None or len(upsets_df) == 0:
        img.save(out_path, "PNG")
        return
    top = upsets_df.head(top_n)
    d = ImageDraw.Draw(img)
    f_team = _load_font(28, bold=True)
    f_score = _load_font(22, bold=False)
    y = 220
    for _, r in top.iterrows():
        w, h = W - 120, 160
        d.rounded_rectangle([60, y, 60 + w, y + h], radius=20, fill=PANEL)
        winner = r.get("winner", "?")
        loser = r.get("loser", "?")
        stage = r.get("stage", "?")
        _team_flag(img, winner, mapping_df, 80, y + 20, size=80)
        d.text((180, y + 20), str(winner), font=f_team, fill=ACCENT)
        _team_flag(img, loser, mapping_df, 80, y + 90, size=60)
        d.text((160, y + 95), str(loser), font=_load_font(22, bold=True), fill=MUTED)
        # badge droite
        d.rounded_rectangle([W - 260, y + 30, W - 80, y + 110], radius=12, fill=RED)
        if "count" in r:
            d.text((W - 230, y + 50), f"{int(r['count'])}x", font=_load_font(28, bold=True), fill=(255, 255, 255))
        elif "p_winner" in r:
            d.text((W - 230, y + 50), f"{100*r['p_winner']:.0f}%", font=_load_font(24, bold=True), fill=(255, 255, 255))
        d.text((W - 230, y + 90), f"stage {stage}", font=_load_font(20), fill=(255, 255, 255))
        y += 180
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_crazy_match(match, mapping_df, out_path, rank=1):
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, f"MATCH FOU #{rank}",
                     f"{match['team_a']} {match['score_a']}-{match['score_b']} {match['team_b']}")
    d = ImageDraw.Draw(img)
    # grand score
    f_score = _load_font(180, bold=True)
    f_team = _load_font(48, bold=True)
    f_stage = _load_font(36, bold=False)
    sa, sb = match["score_a"], match["score_b"]
    _team_flag(img, match["team_a"], mapping_df, 100, 500, size=180)
    d.text((320, 540), str(sa), font=f_score, fill=ACCENT)
    d.text((320, 720), "-", font=f_score, fill=MUTED)
    d.text((320, 760), str(sb), font=f_score, fill=ACCENT2)
    _team_flag(img, match["team_b"], mapping_df, 700, 500, size=180)
    d.text((100, 700), match["team_a"][:18], font=f_team, fill=TEXT)
    d.text((700, 700), match["team_b"][:18], font=f_team, fill=TEXT)
    total = sa + sb
    d.text((60, 1100), f"Total buts: {total}", font=_load_font(40, bold=True), fill=RED)
    d.text((60, 1170), f"Stage: {match['stage']}", font=f_stage, fill=MUTED)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_group_of_death(sim, mapping_df, out_path):
    """Heatmap des points de tous les groupes d'une sim."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "PHASE DE GROUPES", "Points par equipe (1 simulation)")
    d = ImageDraw.Draw(img)
    f_team = _load_font(18, bold=True)
    f_pts = _load_font(20, bold=True)
    gr = sim["group_results"]
    letters = list(gr.keys())
    cols = 3
    rows = 4
    cw = (W - 120) // cols
    ch = (H - 280) // rows
    for idx, L in enumerate(letters):
        c, r = idx % cols, idx // cols
        x0, y0 = 60 + c * cw, 230 + r * ch
        d.rounded_rectangle([x0, y0, x0 + cw - 20, y0 + ch - 20], radius=15, fill=PANEL)
        d.text((x0 + 15, y0 + 10), f"Groupe {L}", font=_load_font(26, bold=True), fill=ACCENT)
        standings = gr[L]["standings"]
        for i, (team, stats) in enumerate(standings):
            ty = y0 + 50 + i * 38
            _team_flag(img, team, mapping_df, x0 + 15, ty, size=30)
            d.text((x0 + 55, ty + 4), team[:18], font=f_team, fill=TEXT)
            col = ACCENT if i == 0 else (ACCENT2 if i == 1 else MUTED)
            d.text((x0 + cw - 70, ty + 4), f"{stats['pts']} pts", font=f_pts, fill=col)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_tunisia_title_scenarios(titles, mapping_df, out_path):
    """Affiche les scenarios de titre (nouveau format: titles = liste de dicts
    {team, scenario} ou ancien format {team, final_opponent, score})."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    n = len(titles)
    if n == 0:
        img.save(out_path, "PNG")
        return
    team = titles[0].get("team", "Tunisia")
    instagram_header(img, f"{team.upper()} CHAMPION ?",
                     f"{n} scenarios ou elle gagne la CDM")
    d = ImageDraw.Draw(img)
    f_team = _load_font(36, bold=True)
    f_score = _load_font(48, bold=True)
    f_lab = _load_font(26, bold=False)
    y = 240
    for i, t in enumerate(titles[:10]):
        d.rounded_rectangle([60, y, W - 60, y + 90], radius=14, fill=PANEL)
        d.text((80, y + 22), f"Scenario #{i+1}", font=f_lab, fill=MUTED)
        # Compat : ancien format a final_opponent/score, nouveau a scenario (texte)
        if "final_opponent" in t:
            d.text((80, y + 50), f"vs {t['final_opponent']}", font=f_team, fill=TEXT)
            d.text((W - 240, y + 22), t.get("score", ""), font=f_score, fill=ACCENT)
        else:
            d.text((80, y + 50), str(t.get("scenario", ""))[:40], font=f_team, fill=TEXT)
        y += 100
    instagram_footer(img)
    img.save(out_path, "PNG")


def _champion_counts(results):
    """Compat layer : renvoie {team: count} quel que soit le format (probs ou counts)."""
    if "champion_counts" in results:
        return dict(results["champion_counts"])
    n = max(1, results.get("n_sims", 1))
    return {t: p * n for t, p in results.get("champion_probs", {}).items()}


def _runner_up_counts(results):
    if "runner_up_counts" in results:
        return dict(results["runner_up_counts"])
    n = max(1, results.get("n_sims", 1))
    return {t: p * n for t, p in results.get("runner_up_probs", {}).items()}


def render_final_podium(results, mapping_df, out_path, top_n=10):
    """Podium final : or / argent / bronze + classement complet (compat nouveau format)."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    n = results["n_sims"]
    cs = _champion_counts(results)
    rs = _runner_up_counts(results)
    instagram_header(img, "PODIUM FINAL", f"Top {top_n} sur {n} simulations")
    d = ImageDraw.Draw(img)
    f_team = _load_font(28, bold=True)
    f_pct = _load_font(34, bold=True)
    top3 = sorted(cs.items(), key=lambda x: -x[1])[:3]
    heights = [260, 200, 150]
    colors = ["#FFD700", "#C0C0C0", "#CD7F32"]
    podium_w = (W - 240) // 3
    for i, (team, val) in enumerate(top3):
        x = 60 + i * (podium_w + 30)
        h = heights[i]
        d.rectangle([x, 760 - h, x + podium_w, 760], fill=colors[i])
        d.rounded_rectangle([x, 760 - h - 80, x + podium_w, 760 - h], radius=12, fill=PANEL)
        _team_flag(img, team, mapping_df, x + 20, 760 - h - 70, size=64)
        d.text((x + 20, 760 - h - 10), team[:18], font=f_team, fill=TEXT)
        d.text((x + 20, 700), f"{100 * val / n:.2f}%", font=f_pct, fill=colors[i])
    # suite top 10
    y = 820
    for i, (team, val) in enumerate(sorted(cs.items(), key=lambda x: -x[1])[3:top_n]):
        d.rounded_rectangle([60, y, W - 60, y + 38], radius=10, fill=PANEL)
        d.text((80, y + 4), f"#{i+4}", font=_load_font(22, bold=True), fill=MUTED)
        _team_flag(img, team, mapping_df, 130, y + 2, size=34)
        d.text((180, y + 4), team[:22], font=f_team, fill=TEXT)
        d.text((W - 200, y + 4), f"{100 * val / n:.2f}%", font=f_pct, fill=ACCENT)
        y += 44
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_goal_distribution(results, out_path):
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "DISTRIBUTION DES BUTS", "Par simulation, phase finale incluse")
    d = ImageDraw.Draw(img)
    g = results.get("goals_total", [])
    if not g:
        img.save(out_path, "PNG")
        return
    arr = np.array(g)
    bins = np.linspace(arr.min(), arr.max(), 30)
    hist, edges = np.histogram(arr, bins=bins)
    max_h = hist.max()
    bar_w = (W - 120) / len(hist)
    y0, y1 = 300, 1200
    for i, h in enumerate(hist):
        bh = int((y1 - y0) * h / max(1, max_h))
        x = 60 + i * bar_w
        d.rectangle([x, y1 - bh, x + bar_w - 2, y1], fill=ACCENT)
    f = _load_font(24, bold=True)
    d.text((60, 250), f"min={arr.min()}  median={int(np.median(arr))}  mean={arr.mean():.1f}  max={arr.max()}",
           font=f, fill=TEXT)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_qualification_chart(finals, mapping_df, out_path, top_n=24):
    """Image 1080x1350 : probabilites de qualification par equipe."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "PROBABILITE DE QUALIFICATION", f"Top {top_n} - {finals['n_sims']} simulations")
    qp = finals["qualification_probs"]
    items = sorted(qp.items(), key=lambda x: -x[1])[:top_n]
    f_team = _load_font(22, bold=True)
    f_pct = _load_font(20, bold=False)
    y = 220
    for i, (team, p) in enumerate(items):
        pct = 100.0 * p
        w, h = W - 120, 36
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([60, y, 60 + w, y + h], radius=10, fill=PANEL)
        _team_flag(img, team, mapping_df, 70, y + 2, size=32)
        d.text((110, y + 6), f"#{i+1}  {team[:20]}", font=f_team, fill=TEXT)
        # barre
        bar_max = w - 250
        bar_w = int(bar_max * pct / 100)
        col = ACCENT if pct >= 70 else (ACCENT2 if pct >= 40 else MUTED)
        d.rectangle([110, y + 30, 110 + bar_w, y + 33], fill=col)
        d.text((W - 160, y + 6), f"{pct:.1f}%", font=f_pct, fill=col)
        y += 42
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_win_probability_histogram(finals, out_path):
    """Histogramme des probas de titre en image 1080x1350."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "DISTRIBUTION PROBA TITRE",
                     f"{finals['n_sims']} simulations - {len(finals['champion_probs'])} equipes")
    d = ImageDraw.Draw(img)
    probs = [100.0 * p for p in finals["champion_probs"].values()]
    if not probs:
        img.save(out_path, "PNG")
        return
    bins = np.linspace(0, max(probs) + 1, 21)
    hist, edges = np.histogram(probs, bins=bins)
    max_h = hist.max()
    y0, y1 = 280, 1200
    bar_w = (W - 120) / len(hist)
    for i, h in enumerate(hist):
        bh = int((y1 - y0) * h / max(1, max_h))
        x = 60 + i * bar_w
        col = ACCENT if i >= 8 else (ACCENT2 if i >= 4 else MUTED)
        d.rectangle([x, y1 - bh, x + bar_w - 2, y1], fill=col)
    f = _load_font(22, bold=True)
    d.text((60, 250), f"mediane={np.median(probs):.2f}%  p95={np.percentile(probs,95):.2f}%  max={max(probs):.2f}%",
           font=f, fill=TEXT)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_tunisia_story(finals, mapping_df, out_path):
    """Story Tunisie : combine parcours + match-ups les plus probables."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    tun = finals.get("tunisia_summary", {})
    team = tun.get("team", "Tunisia")
    instagram_header(img, f"STORY {team.upper()}", f"Parcours sur {finals['n_sims']} simulations")
    # KPIs en haut
    f_kpi = _load_font(28, bold=True)
    f_lbl = _load_font(18, bold=False)
    d = ImageDraw.Draw(img)
    kpis = [
        ("Qualif", tun.get("pct_qualification", 0)),
        ("R32", tun.get("pct_R32", 0)),
        ("R16", tun.get("pct_R16", 0)),
        ("QF", tun.get("pct_QF", 0)),
        ("Titre", tun.get("pct_champion", 0)),
    ]
    kw = (W - 120) // 5
    for i, (lbl, val) in enumerate(kpis):
        x = 60 + i * kw
        d.rounded_rectangle([x, 210, x + kw - 10, 360], radius=14, fill=PANEL)
        d.text((x + 12, 220), lbl, font=f_lbl, fill=MUTED)
        d.text((x + 12, 250), f"{val:.1f}%", font=f_kpi, fill=ACCENT2)
    # Match-ups les plus probables impliquant tunisie
    d.text((60, 400), "Matchs les plus probables impliquant l'equipe", font=_load_font(26, bold=True), fill=ACCENT)
    y = 450
    # on prend les slots R32 ou Tunisie est impliquee
    if finals.get("sample_sim"):
        gr = finals["sample_sim"]["group_results"]
        group_letter = None
        for L, info in gr.items():
            if team in [t for t, _ in info["standings"]]:
                group_letter = L
                break
        if group_letter:
            for m in gr[group_letter]["matches"]:
                if team in (m["team_a"], m["team_b"]):
                    opp = m["team_b"] if team == m["team_a"] else m["team_a"]
                    p_win = m["p_home_win"] if m["winner"] == "home" else m["p_away_win"]
                    p_loss = m["p_away_win"] if m["winner"] == "home" else m["p_home_win"]
                    # On prend P(team gagne)
                    if team == m["team_a"]:
                        p_self = m["p_home_win"]
                    else:
                        p_self = m["p_away_win"]
                    d.rounded_rectangle([60, y, W - 60, y + 100], radius=14, fill=PANEL)
                    d.text((80, y + 12), f"vs {opp}", font=_load_font(26, bold=True), fill=TEXT)
                    # drapeau
                    _team_flag(img, opp, mapping_df, W - 200, y + 12, size=64)
                    # bar
                    d.rectangle([80, y + 60, 80 + int(900 * p_self / 100), y + 78], fill=ACCENT)
                    d.text((80, y + 82), f"P({team} gagne) = {100*p_self:.1f}%", font=_load_font(20), fill=ACCENT)
                    y += 110
    # Upcoming path : % chance de finir 1er/2e/3e du groupe
    d.text((60, y + 20), f"Statut dans le groupe : {tun.get('pct_qualification', 0):.1f}% qualification",
           font=_load_font(24, bold=True), fill=TEXT)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_most_probable_scenario(scenario, mapping_df, out_path):
    """Affiche le scenario le plus probable : bracket vertical + champion."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "MOST PROBABLE TIMELINE", "Argmax par slot - reconstruction synthetique")
    d = ImageDraw.Draw(img)
    # Bracket vertical
    bracket = scenario["bracket"]
    stages = ["R32", "R16", "QF", "SF", "F"]
    n_per = {"R32": 16, "R16": 8, "QF": 4, "SF": 2, "F": 1}
    col_x = {s: 60 + i * 210 for i, s in enumerate(stages)}
    y0, y1 = 240, 1180
    f_team = _load_font(16, bold=True)
    f_score = _load_font(16, bold=False)
    for stage in stages:
        n = n_per[stage]
        step = (y1 - y0) / n
        ms = bracket[stage]
        for i, m in enumerate(ms):
            y = int(y0 + step * i + step / 2)
            w, h = 190, 50
            d.rounded_rectangle([col_x[stage], y - h // 2, col_x[stage] + w, y + h // 2],
                                radius=10, fill=PANEL)
            _team_flag(img, m["team_a"], mapping_df, col_x[stage] + 4, y - h // 2 + 4, size=32)
            d.text((col_x[stage] + 44, y - 20), m["team_a"][:14], font=f_team, fill=TEXT)
            d.text((col_x[stage] + w - 22, y - 20), str(m["score_a"]), font=f_score, fill=TEXT)
            _team_flag(img, m["team_b"], mapping_df, col_x[stage] + 4, y + 4, size=32)
            d.text((col_x[stage] + 44, y + 8), m["team_b"][:14], font=f_team, fill=TEXT)
            d.text((col_x[stage] + w - 22, y + 8), str(m["score_b"]), font=f_score, fill=TEXT)
            wcol = ACCENT if m["winner"] == "home" else ACCENT2
            d.rectangle([col_x[stage], y - h // 2, col_x[stage] + 4, y + h // 2], fill=wcol)
    champ = scenario.get("champion", "")
    if champ:
        f = _load_font(32, bold=True)
        d.text((60, H - 110), f"CHAMPION: {champ}", font=f, fill=RED)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_chaos_scenario(scenario, mapping_df, out_path):
    """Affiche le scenario le plus chaotique avec upsets surlignes."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "CHAOS TIMELINE", "Scenario le plus improbable detecte")
    d = ImageDraw.Draw(img)
    bracket = scenario["bracket"]
    stages = ["R32", "R16", "QF", "SF", "F"]
    n_per = {"R32": 16, "R16": 8, "QF": 4, "SF": 2, "F": 1}
    col_x = {s: 60 + i * 210 for i, s in enumerate(stages)}
    y0, y1 = 280, 1100
    f_team = _load_font(15, bold=True)
    f_score = _load_font(15, bold=False)
    upset_keys = set()
    for u in scenario.get("upset_matches", []):
        upset_keys.add((u["stage"], u["winner"], u["loser"]))
    for stage in stages:
        n = n_per[stage]
        step = (y1 - y0) / n
        ms = bracket[stage]
        for i, m in enumerate(ms):
            y = int(y0 + step * i + step / 2)
            w, h = 190, 50
            winner_team = m["team_a"] if m["winner"] == "home" else m["team_b"]
            loser_team = m["team_b"] if m["winner"] == "home" else m["team_a"]
            is_upset = (stage, winner_team, loser_team) in upset_keys
            bg = "#3a1a1a" if is_upset else PANEL
            d.rounded_rectangle([col_x[stage], y - h // 2, col_x[stage] + w, y + h // 2],
                                radius=10, fill=bg)
            _team_flag(img, m["team_a"], mapping_df, col_x[stage] + 4, y - h // 2 + 4, size=32)
            d.text((col_x[stage] + 44, y - 20), m["team_a"][:14], font=f_team, fill=TEXT)
            d.text((col_x[stage] + w - 22, y - 20), str(m["score_a"]), font=f_score, fill=TEXT)
            _team_flag(img, m["team_b"], mapping_df, col_x[stage] + 4, y + 4, size=32)
            d.text((col_x[stage] + 44, y + 8), m["team_b"][:14], font=f_team, fill=TEXT)
            d.text((col_x[stage] + w - 22, y + 8), str(m["score_b"]), font=f_score, fill=TEXT)
            wcol = RED if is_upset else (ACCENT if m["winner"] == "home" else ACCENT2)
            d.rectangle([col_x[stage], y - h // 2, col_x[stage] + 4, y + h // 2], fill=wcol)
    champ = scenario.get("champion", "")
    if champ:
        f = _load_font(32, bold=True)
        d.text((60, 1130), f"UPSET CHAMPION: {champ}", font=f, fill=RED)
    n_upsets = len(scenario.get("upset_matches", []))
    d.text((60, 1190), f"Upsets detectes: {n_upsets}", font=_load_font(24, bold=True), fill=RED)
    instagram_footer(img)
    img.save(out_path, "PNG")


def render_stage_distribution(finals, mapping_df, out_path, top_n=10):
    """Image 1080x1350 : distribution des stades atteints par top equipes."""
    W, H = 1080, 1350
    img = _gradient_bg(W, H)
    instagram_header(img, "DISTRIBUTION DES STADES", f"Top {top_n} - {finals['n_sims']} simulations")
    teams_all = sorted(finals["champion_probs"].keys(),
                       key=lambda t: -finals["champion_probs"][t])[:top_n]
    stages = ["R32", "R16", "QF", "SF", "F", "WINNER"]
    palette = [ACCENT, ACCENT2, TEAL, "#9b5de5", "#f15bb5", RED]
    d = ImageDraw.Draw(img)
    y = 220
    for i, team in enumerate(teams_all):
        d.rounded_rectangle([60, y, W - 60, y + 90], radius=12, fill=PANEL)
        _team_flag(img, team, mapping_df, 70, y + 12, size=64)
        d.text((150, y + 30), team[:18], font=_load_font(26, bold=True), fill=TEXT)
        # barres empilees horizontalement (small multiples)
        bx0, bx1 = 150, W - 80
        bw = bx1 - bx0
        cur = bx0
        for j, st in enumerate(stages):
            p = 100.0 * finals["stage_reach_probs"].get(st, {}).get(team, 0)
            seg_w = int(bw * p / 100)
            if seg_w > 0:
                d.rectangle([cur, y + 75, cur + seg_w, y + 85], fill=palette[j])
            cur += seg_w
        y += 100
    # legende
    y += 20
    f = _load_font(20, bold=True)
    for j, st in enumerate(stages):
        d.rectangle([60 + j * 160, y, 80 + j * 160, y + 20], fill=palette[j])
        d.text((90 + j * 160, y), st, font=f, fill=TEXT)
    instagram_footer(img)
    img.save(out_path, "PNG")


# ---------------------------------------------------------------------------
# Pipeline de generation
# ---------------------------------------------------------------------------
def generate_all_assets(results, strengths_df, mapping_df, out_dir):
    """Genere tous les assets Instagram (legacy + probabilistes)."""
    os.makedirs(out_dir, exist_ok=True)
    files = []
    # Legacy assets
    files.append(_save(lambda p: render_strength_ranking(strengths_df, mapping_df, p), out_dir, "01_strength_ranking.png"))
    files.append(_save(lambda p: render_champion_pie(results, mapping_df, p), out_dir, "02_champion_pies.png"))
    files.append(_save(lambda p: render_tunisia_journey(results["tunisia_summary"], mapping_df, p), out_dir, "03_tunisia_journey.png"))
    if results.get("sample_sim"):
        files.append(_save(lambda p: render_bracket(results["sample_sim"], mapping_df, p), out_dir, "04_bracket_example.png"))
        files.append(_save(lambda p: render_group_of_death(results["sample_sim"], mapping_df, p), out_dir, "05_group_stage.png"))
    # Top upsets : on prend les upsets du chaos sim (unique source dispo)
    from simulation.simulator import build_scenarios
    chaos = None
    if results.get("sample_sim"):
        _, chaos = build_scenarios(results, results["sample_sim"]["group_results"])
    if chaos and chaos.get("upset_matches"):
        up_df = pd.DataFrame(chaos["upset_matches"]).head(10)
        files.append(_save(lambda p: render_top_upsets(up_df, mapping_df, p), out_dir, "06_top_upsets.png"))
    # New probabilistic assets
    files.append(_save(lambda p: render_qualification_chart(results, mapping_df, p), out_dir, "11_qualification_probs.png"))
    files.append(_save(lambda p: render_win_probability_histogram(results, p), out_dir, "12_win_probability_hist.png"))
    files.append(_save(lambda p: render_stage_distribution(results, mapping_df, p), out_dir, "13_stage_distribution.png"))
    files.append(_save(lambda p: render_tunisia_story(results, mapping_df, p), out_dir, "14_tunisia_story.png"))
    # Scenarios
    if results.get("sample_sim"):
        from simulation.simulator import build_scenarios
        most, chaos = build_scenarios(results, results["sample_sim"]["group_results"])
        files.append(_save(lambda p: render_most_probable_scenario(most, mapping_df, p), out_dir, "15_most_probable_scenario.png"))
        if chaos:
            files.append(_save(lambda p: render_chaos_scenario(chaos, mapping_df, p), out_dir, "16_chaos_scenario.png"))
    # Podium
    files.append(_save(lambda p: render_final_podium(results, mapping_df, p), out_dir, "09_podium.png"))
    # Goals
    files.append(_save(lambda p: render_goal_distribution(results, p), out_dir, "10_goal_distribution.png"))
    return files


def _save(render_fn, out_dir, name):
    path = os.path.join(out_dir, name)
    render_fn(path)
    return path


def _noop(path):
    from PIL import Image
    Image.new("RGB", (1080, 1350), (14, 17, 23)).save(path, "PNG")
