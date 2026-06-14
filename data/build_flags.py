"""
Telechargement des drapeaux depuis flagcdn.com + generation de teams_mapping.csv.
Mapping team (tel qu'il apparait dans le dataset) -> code ISO 3166-1 alpha-2.
"""

import os
import time
import requests
import pandas as pd

from data.qualified_teams_2026 import all_teams


# Mapping curatif : nom du dataset -> code ISO alpha-2
TEAM_TO_ISO = {
    "Afghanistan": "af", "Albania": "al", "Algeria": "dz", "Andorra": "ad",
    "Angola": "ao", "Anguilla": "ai", "Antigua and Barbuda": "ag",
    "Argentina": "ar", "Armenia": "am", "Aruba": "aw", "Australia": "au",
    "Austria": "at", "Azerbaijan": "az", "Bahamas": "bs", "Bahrain": "bh",
    "Bangladesh": "bd", "Barbados": "bb", "Belarus": "by", "Belgium": "be",
    "Belize": "bz", "Benin": "bj", "Bermuda": "bm", "Bhutan": "bt",
    "Bolivia": "bo", "Bonaire": "bq", "Bosnia and Herzegovina": "ba",
    "Botswana": "bw", "Brazil": "br", "British Virgin Islands": "vg",
    "Brunei": "bn", "Bulgaria": "bg", "Burkina Faso": "bf", "Burundi": "bi",
    "Cambodia": "kh", "Cameroon": "cm", "Canada": "ca", "Cape Verde": "cv",
    "Cayman Islands": "ky", "Central African Republic": "cf", "Chad": "td",
    "Chile": "cl", "China": "cn", "Chinese Taipei": "tw", "Colombia": "co",
    "Comoros": "km", "Congo": "cg", "DR Congo": "cd", "Costa Rica": "cr",
    "Croatia": "hr", "Cuba": "cu", "Curacao": "cw", "Cyprus": "cy",
    "Czech Republic": "cz", "Denmark": "dk", "Djibouti": "dj",
    "Dominica": "dm", "Dominican Republic": "do", "Ecuador": "ec",
    "Egypt": "eg", "El Salvador": "sv", "England": "gb-eng",
    "Equatorial Guinea": "gq", "Eritrea": "er", "Estonia": "ee",
    "Eswatini": "sz", "Ethiopia": "et", "Faroe Islands": "fo",
    "Fiji": "fj", "Finland": "fi", "France": "fr", "Gabon": "ga",
    "Gambia": "gm", "Georgia": "ge", "Germany": "de", "Ghana": "gh",
    "Gibraltar": "gi", "Greece": "gr", "Grenada": "gd", "Guadeloupe": "gp",
    "Guatemala": "gt", "Guinea": "gn", "Guinea-Bissau": "gw", "Guyana": "gy",
    "Haiti": "ht", "Honduras": "hn", "Hong Kong": "hk", "Hungary": "hu",
    "Iceland": "is", "India": "in", "Indonesia": "id", "Iran": "ir",
    "Iraq": "iq", "Ireland": "ie", "Israel": "il", "Italy": "it",
    "Ivory Coast": "ci", "Jamaica": "jm", "Japan": "jp", "Jordan": "jo",
    "Kazakhstan": "kz", "Kenya": "ke", "Kosovo": "xk", "Kuwait": "kw",
    "Kyrgyzstan": "kg", "Laos": "la", "Latvia": "lv", "Lebanon": "lb",
    "Lesotho": "ls", "Liberia": "lr", "Libya": "ly", "Liechtenstein": "li",
    "Lithuania": "lt", "Luxembourg": "lu", "Macao": "mo",
    "North Macedonia": "mk", "Madagascar": "mg", "Malawi": "mw",
    "Malaysia": "my", "Maldives": "mv", "Mali": "ml", "Malta": "mt",
    "Martinique": "mq", "Mauritania": "mr", "Mauritius": "mu", "Mexico": "mx",
    "Moldova": "md", "Mongolia": "mn", "Montenegro": "me", "Montserrat": "ms",
    "Morocco": "ma", "Mozambique": "mz", "Myanmar": "mm", "Namibia": "na",
    "Nepal": "np", "Netherlands": "nl", "New Caledonia": "nc",
    "New Zealand": "nz", "Nicaragua": "ni", "Niger": "ne", "Nigeria": "ng",
    "North Korea": "kp", "Northern Ireland": "gb-nir", "Norway": "no",
    "Oman": "om", "Pakistan": "pk", "Palestine": "ps", "Panama": "pa",
    "Papua New Guinea": "pg", "Paraguay": "py", "Peru": "pe",
    "Philippines": "ph", "Poland": "pl", "Portugal": "pt", "Qatar": "qa",
    "Reunion": "re", "Romania": "ro", "Russia": "ru", "Rwanda": "rw",
    "Saint Kitts and Nevis": "kn", "Saint Lucia": "lc",
    "Saint Vincent and the Grenadines": "vc", "Samoa": "ws",
    "San Marino": "sm", "Sao Tome and Principe": "st", "Saudi Arabia": "sa",
    "Scotland": "gb-sct", "Senegal": "sn", "Serbia": "rs", "Seychelles": "sc",
    "Sierra Leone": "sl", "Singapore": "sg", "Slovakia": "sk", "Slovenia": "si",
    "Solomon Islands": "sb", "Somalia": "so", "South Africa": "za",
    "South Korea": "kr", "South Sudan": "ss", "Spain": "es",
    "Sri Lanka": "lk", "Sudan": "sd", "Suriname": "sr", "Sweden": "se",
    "Switzerland": "ch", "Syria": "sy", "Tahiti": "pf", "Taiwan": "tw",
    "Tajikistan": "tj", "Tanzania": "tz", "Thailand": "th",
    "Timor-Leste": "tl", "Togo": "tg", "Trinidad and Tobago": "tt",
    "Tunisia": "tn", "Turkey": "tr", "Turkmenistan": "tm", "Turks and Caicos Islands": "tc",
    "Uganda": "ug", "Ukraine": "ua", "United Arab Emirates": "ae",
    "United States": "us", "Uruguay": "uy", "Uzbekistan": "uz",
    "Vanuatu": "vu", "Venezuela": "ve", "Vietnam": "vn", "Wales": "gb-wls",
    "Yemen": "ye", "Zambia": "zm", "Zimbabwe": "zw",
}

FLAG_BASE_URL = "https://flagcdn.com/w160/{code}.png"
FLAG_FALLBACK_URL = "https://flagcdn.com/w160/{code}.png"


def iso_to_emoji(iso):
    if not iso or len(iso) < 2:
        return ""
    base = ord(iso[0].upper()) - ord("A") + 0x1F1E6
    base2 = ord(iso[1].upper()) - ord("A") + 0x1F1E6
    return chr(base) + chr(base2)


def download_flag(team, code, out_dir, retries=2):
    path = os.path.join(out_dir, f"{code}.png")
    if os.path.exists(path):
        return path
    for i in range(retries + 1):
        try:
            r = requests.get(FLAG_BASE_URL.format(code=code), timeout=5)
            if r.status_code == 200 and len(r.content) > 50:
                with open(path, "wb") as f:
                    f.write(r.content)
                return path
        except Exception:
            pass
        time.sleep(0.2)
    return None


def build_mapping(teams=None):
    """Construit le mapping pour une liste de teams (defaut = WC 2026 + toutes les
    equipes du dataset si accessible)."""
    if teams is None:
        teams = list(all_teams())
        # Etend avec toutes les equipes du dataset pour le strength ranking
        try:
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            df = pd.read_csv(os.path.join(base, "data", "matches_weighted.csv"))
            all_in_data = sorted(set(df["home_team"]).union(df["away_team"]))
            for t in all_in_data:
                if t not in teams:
                    teams.append(t)
        except Exception:
            pass
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    flags_dir = os.path.join(base, "flags")
    os.makedirs(flags_dir, exist_ok=True)

    rows = []
    seen_codes = set()
    for team in teams:
        code = TEAM_TO_ISO.get(team)
        if not code:
            rows.append({"team": team, "country_code": "", "flag_path": "", "emoji": ""})
            continue
        path = download_flag(team, code, flags_dir)
        # Si conflit de code entre teams (ex: England / Scotland qui utilisent gb-eng / gb-sct),
        # on garde le code distinct donc pas de collision.
        seen_codes.add(code)
        rows.append({
            "team": team,
            "country_code": code,
            "flag_path": path or "",
            "emoji": iso_to_emoji(code),
        })

    out_csv = os.path.join(flags_dir, "teams_mapping.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[flags] Mapping ecrit -> {out_csv} ({len(rows)} equipes)")
    return rows


def load_mapping(path=None):
    if path is None:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(base, "flags", "teams_mapping.csv")
    if not os.path.exists(path):
        return build_mapping()
    return pd.read_csv(path)


def get_flag_path(team, mapping_df):
    row = mapping_df.loc[mapping_df["team"] == team]
    if row.empty:
        return None
    return row.iloc[0].get("flag_path") or None


if __name__ == "__main__":
    build_mapping()
