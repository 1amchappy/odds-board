"""Shared pieces for every page: secrets, password, odds math, API calls, demo data."""
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
import streamlit as st

BASE = "https://api.the-odds-api.com/v4"
REGIONS = "us"
GAME_MARKETS = ["h2h", "spreads", "totals"]
ONE_SIDED_VIG = 0.07      # "Yes"-only markets (anytime TD/goal): assume ~7% vig is baked in
MIN_OTHER_BOOKS = 2       # need this many other books at the same number to judge a price
LINES_CACHE_MIN = 10      # game lines are reused for 10 minutes before an automatic refresh
PROPS_CACHE_MIN = 180     # props are reused for 3 hours unless you tap Refresh

SPORTS = {
    "NFL": ("americanfootball_nfl", ["player_pass_yds", "player_pass_tds", "player_pass_interceptions",
                                     "player_rush_yds", "player_receptions", "player_reception_yds",
                                     "player_anytime_td"]),
    "College Football": ("americanfootball_ncaaf", ["player_pass_yds", "player_rush_yds",
                                                    "player_reception_yds", "player_anytime_td"]),
    "NBA": ("basketball_nba", ["player_points", "player_rebounds", "player_assists",
                               "player_threes", "player_points_rebounds_assists"]),
    "College Basketball": ("basketball_ncaab", ["player_points", "player_rebounds", "player_assists"]),
    "NHL": ("icehockey_nhl", ["player_points", "player_shots_on_goal",
                              "player_goal_scorer_anytime", "player_total_saves"]),
    "MLB": ("baseball_mlb", ["batter_hits", "batter_total_bases", "batter_home_runs", "pitcher_strikeouts"]),
}
BOOK_NAMES = {
    "draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars",
    "caesars": "Caesars", "espnbet": "ESPN BET", "betrivers": "BetRivers", "fanatics": "Fanatics",
    "hardrockbet": "Hard Rock", "ballybet": "Bally Bet", "bovada": "Bovada", "betonlineag": "BetOnline",
    "lowvig": "LowVig", "mybookieag": "MyBookie", "betus": "BetUS", "pinnacle": "Pinnacle",
}
TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


def secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:      # no secrets file at all (running locally without one)
        return ""


API_KEY = secret("ODDS_API_KEY")
APP_PASSWORD = secret("APP_PASSWORD")
DEMO = not API_KEY


def require_password():
    if APP_PASSWORD and not st.session_state.get("authed"):
        st.title("🎯 Odds Board")
        pw = st.text_input("Password", type="password")
        if pw and pw == APP_PASSWORD:
            st.session_state.authed = True
            st.rerun()
        elif pw:
            st.error("Wrong password")
        st.stop()


def nonce(sport):
    """Changes when you tap Refresh, which forces fresh odds for that sport on every page."""
    return st.session_state.setdefault("nonce", {}).get(sport, 0)


def bump_nonce(sport):
    st.session_state.setdefault("nonce", {})[sport] = nonce(sport) + 1


# ---------------------------------------------------------------- odds math
def to_prob(a):
    a = float(a)
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


def to_decimal(a):
    a = float(a)
    return 1 + (100 / -a if a < 0 else a / 100)


def to_american(p):
    p = float(np.clip(p, 0.01, 0.99))
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def fmt_odds(a):
    a = int(a)
    return f"+{a}" if a > 0 else str(a)


def fair_over_prob(over_price, under_price):
    """De-vig an over/under pair -> fair probability of the over."""
    if over_price is not None and under_price is not None:
        po, pu = to_prob(over_price), to_prob(under_price)
        return po / (po + pu)
    if over_price is not None:
        return to_prob(over_price) / (1 + ONE_SIDED_VIG)
    return 1 - to_prob(under_price) / (1 + ONE_SIDED_VIG)


def book_name(k):
    return BOOK_NAMES.get(k, k)


def short_team(name):
    return name.split()[-1] if name not in ("Over", "Under") else name


# ---------------------------------------------------------------- demo data
DEMO_GAMES = [  # home, away, home spread, total, home ML, away ML, hours from now, props
    ("Kansas City Chiefs", "Buffalo Bills", -2.5, 47.5, -135, 115, 26, [
        ("Patrick Mahomes", "player_pass_yds", 262.5, -115, -105), ("Patrick Mahomes", "player_pass_tds", 1.5, -150, 120),
        ("Patrick Mahomes", "player_pass_interceptions", 0.5, 105, -135), ("Patrick Mahomes", "player_rush_yds", 18.5, -110, -110),
        ("Patrick Mahomes", "player_anytime_td", None, 400, None),
        ("Rashee Rice", "player_receptions", 6.5, -120, -105), ("Rashee Rice", "player_reception_yds", 72.5, -110, -110),
        ("Rashee Rice", "player_anytime_td", None, 115, None),
        ("Travis Kelce", "player_receptions", 5.5, 105, -130), ("Travis Kelce", "player_reception_yds", 54.5, -115, -105),
        ("Travis Kelce", "player_anytime_td", None, 170, None),
        ("Xavier Worthy", "player_receptions", 3.5, -125, 100), ("Xavier Worthy", "player_reception_yds", 44.5, -110, -110),
        ("Xavier Worthy", "player_anytime_td", None, 240, None),
        ("Josh Allen", "player_pass_yds", 245.5, -110, -110), ("Josh Allen", "player_pass_tds", 1.5, -135, 110),
        ("Josh Allen", "player_pass_interceptions", 0.5, -105, -115), ("Josh Allen", "player_rush_yds", 34.5, -115, -105),
        ("Josh Allen", "player_anytime_td", None, 150, None),
        ("James Cook", "player_rush_yds", 68.5, -110, -110), ("James Cook", "player_receptions", 2.5, 110, -135),
        ("James Cook", "player_reception_yds", 17.5, -110, -110), ("James Cook", "player_anytime_td", None, -110, None),
        ("DJ Moore", "player_receptions", 4.5, -105, -115), ("DJ Moore", "player_reception_yds", 55.5, -110, -110),
        ("DJ Moore", "player_anytime_td", None, 200, None),
        ("Khalil Shakir", "player_receptions", 3.5, -110, -110), ("Khalil Shakir", "player_reception_yds", 38.5, -110, -110),
    ]),
    ("Philadelphia Eagles", "Dallas Cowboys", -6.5, 44.5, -280, 230, 50, [
        ("Saquon Barkley", "player_rush_yds", 84.5, -115, -105), ("Saquon Barkley", "player_receptions", 2.5, -120, -105),
        ("Saquon Barkley", "player_reception_yds", 18.5, -110, -110), ("Saquon Barkley", "player_anytime_td", None, -165, None),
        ("DeVonta Smith", "player_receptions", 4.5, -110, -110), ("DeVonta Smith", "player_reception_yds", 58.5, -110, -110),
        ("DeVonta Smith", "player_anytime_td", None, 180, None),
        ("Dak Prescott", "player_pass_yds", 238.5, -110, -110), ("Dak Prescott", "player_pass_tds", 1.5, 120, -150),
        ("Dak Prescott", "player_pass_interceptions", 0.5, -130, 100),
        ("CeeDee Lamb", "player_receptions", 6.5, -105, -115), ("CeeDee Lamb", "player_reception_yds", 74.5, -115, -105),
        ("CeeDee Lamb", "player_anytime_td", None, 150, None),
        ("George Pickens", "player_receptions", 4.5, 105, -130), ("George Pickens", "player_reception_yds", 56.5, -110, -110),
        ("George Pickens", "player_anytime_td", None, 210, None),
    ]),
    ("Detroit Lions", "Green Bay Packers", -3.0, 49.5, -165, 140, 74, [
        ("Jared Goff", "player_pass_yds", 254.5, -110, -110), ("Jared Goff", "player_pass_tds", 1.5, -165, 130),
        ("Jared Goff", "player_pass_interceptions", 0.5, 100, -130),
        ("Jahmyr Gibbs", "player_rush_yds", 72.5, -110, -110), ("Jahmyr Gibbs", "player_receptions", 3.5, -105, -120),
        ("Jahmyr Gibbs", "player_reception_yds", 26.5, -110, -110), ("Jahmyr Gibbs", "player_anytime_td", None, -140, None),
        ("Amon-Ra St. Brown", "player_receptions", 7.5, 110, -140), ("Amon-Ra St. Brown", "player_reception_yds", 82.5, -110, -110),
        ("Amon-Ra St. Brown", "player_anytime_td", None, 120, None),
        ("Jordan Love", "player_pass_yds", 236.5, -110, -110), ("Jordan Love", "player_pass_tds", 1.5, -125, 100),
        ("Jordan Love", "player_pass_interceptions", 0.5, -115, -105),
        ("Tucker Kraft", "player_receptions", 4.5, 110, -140), ("Tucker Kraft", "player_reception_yds", 46.5, -110, -110),
        ("Tucker Kraft", "player_anytime_td", None, 220, None),
    ]),
]
DEMO_BOOKS = {"draftkings": (0, 0.0), "fanduel": (6, 1.0), "betmgm": (-5, -1.0), "williamhill_us": (3, 0.0)}


def demo_events(with_props=False):
    now = datetime.now(timezone.utc)
    events = []
    for i, (home, away, spr, tot, mlh, mla, hrs, props) in enumerate(DEMO_GAMES):
        bms = []
        for b, (s, line_shift) in DEMO_BOOKS.items():
            mk = {"h2h": [{"name": home, "price": mlh + s}, {"name": away, "price": mla - s}],
                  "spreads": [{"name": home, "price": -110 + s, "point": spr},
                              {"name": away, "price": -110 - s, "point": -spr}],
                  "totals": [{"name": "Over", "price": -110 + s, "point": tot},
                             {"name": "Under", "price": -110 - s, "point": tot}]}
            if i == 1 and b == "williamhill_us":          # planted soft moneyline
                mk["h2h"] = [{"name": home, "price": -255}, {"name": away, "price": 255}]
            if with_props:
                for player, m, line, po, pu in props:
                    if (b, player, m) == ("fanduel", "Travis Kelce", "player_receptions"):
                        po, pu = 135, -165                  # planted soft prop
                    else:
                        po, pu = po + s, (None if pu is None else pu - s)
                    if line is None:
                        mk.setdefault(m, []).append({"name": "Yes", "description": player, "price": po})
                    else:
                        ln = line + line_shift if "yds" in m else line
                        mk.setdefault(m, []).extend(
                            [{"name": "Over", "description": player, "price": po, "point": ln},
                             {"name": "Under", "description": player, "price": pu, "point": ln}])
            bms.append({"key": b, "title": b, "markets": [{"key": k, "outcomes": v} for k, v in mk.items()]})
        events.append({"id": f"demo{i}", "home_team": home, "away_team": away,
                       "commence_time": (now + timedelta(hours=hrs)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "bookmakers": bms})
    return events


# ---------------------------------------------------------------- API calls (cached)
def api_get(path, params):
    r = requests.get(BASE + path, params={**params, "apiKey": API_KEY}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Odds API error {r.status_code}: {r.text[:200]}")
    return r.json(), r.headers.get("x-requests-remaining")


@st.cache_data(ttl=LINES_CACHE_MIN * 60, show_spinner=False)
def fetch_lines(sport_key, nonce_value):
    """Spread / total / moneyline for every game in a sport (~3 credits)."""
    fetched = datetime.now(timezone.utc)
    if DEMO:
        return demo_events(), None, fetched
    data, remaining = api_get(f"/sports/{sport_key}/odds",
                              {"regions": REGIONS, "markets": ",".join(GAME_MARKETS), "oddsFormat": "american"})
    return data, remaining, fetched


@st.cache_data(ttl=PROPS_CACHE_MIN * 60, show_spinner=False)
def fetch_props(sport_key, event_id, markets, nonce_value):
    """Player props for one game (~1 credit per market returned)."""
    fetched = datetime.now(timezone.utc)
    if DEMO:
        return next(e for e in demo_events(with_props=True) if e["id"] == event_id), None, fetched
    data, remaining = api_get(f"/sports/{sport_key}/events/{event_id}/odds",
                              {"regions": REGIONS, "markets": ",".join(markets), "oddsFormat": "american"})
    return data, remaining, fetched


def event_time(ev):
    return datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
