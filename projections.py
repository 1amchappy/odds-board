"""Projections: player props -> projected stats -> DraftKings / FanDuel points, for NFL, CFB, NBA, NHL and MLB."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

import proj_engine as P
from common import DEMO, TEAM_ABBR, bump_nonce, event_time, fetch_lines, fetch_props, nonce

SHORT = {"NFL": "NFL", "CFB": "College Football", "NBA": "NBA", "NHL": "NHL", "MLB": "MLB"}
NHL_ABBR = {
    "Anaheim Ducks": "ANA", "Boston Bruins": "BOS", "Buffalo Sabres": "BUF", "Calgary Flames": "CGY",
    "Carolina Hurricanes": "CAR", "Chicago Blackhawks": "CHI", "Colorado Avalanche": "COL",
    "Columbus Blue Jackets": "CBJ", "Dallas Stars": "DAL", "Detroit Red Wings": "DET", "Edmonton Oilers": "EDM",
    "Florida Panthers": "FLA", "Los Angeles Kings": "LAK", "Minnesota Wild": "MIN", "Montréal Canadiens": "MTL",
    "Montreal Canadiens": "MTL", "Nashville Predators": "NSH", "New Jersey Devils": "NJD", "New York Islanders": "NYI",
    "New York Rangers": "NYR", "Ottawa Senators": "OTT", "Philadelphia Flyers": "PHI", "Pittsburgh Penguins": "PIT",
    "San Jose Sharks": "SJS", "Seattle Kraken": "SEA", "St Louis Blues": "STL", "St. Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL", "Toronto Maple Leafs": "TOR", "Utah Mammoth": "UTA", "Utah Hockey Club": "UTA",
    "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK", "Washington Capitals": "WSH", "Winnipeg Jets": "WPG",
}


# ---------------------------------------------------------------- rosters (who plays for which team)
@st.cache_data(ttl=12 * 3600, show_spinner=False)
def nfl_roster():
    import nflreadpy as nfl
    now = datetime.now()
    season = now.year if now.month >= 8 else now.year - 1
    r = nfl.load_rosters([season]).to_pandas()
    r = r[r["position"].isin(["QB", "RB", "WR", "TE", "FB"])].copy()
    r["key"] = r["full_name"].map(P.norm_name)
    r = r.sort_values("week").drop_duplicates("key", keep="last")
    return dict(zip(r["key"], r["team"])), dict(zip(r["key"], r["position"]))


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def nhl_roster(team_abbr):
    """Current roster from the NHL's public site API: normalized name -> team."""
    r = requests.get(f"https://api-web.nhle.com/v1/roster/{team_abbr}/current", timeout=15)
    r.raise_for_status()
    out = {}
    for group in r.json().values():
        if not isinstance(group, list):
            continue
        for p in group:
            first = (p.get("firstName") or {}).get("default", "")
            last = (p.get("lastName") or {}).get("default", "")
            if last:
                out[P.norm_name(f"{first} {last}")] = team_abbr
    return out


# ---------------------------------------------------------------- page
st.title("📊 Projections")
choice = st.segmented_control("Sport", list(SHORT), default="NFL", key="proj_sport", label_visibility="collapsed")
sport = SHORT[choice or "NFL"]
cfg = P.SPORTS[sport]
st.caption(f"{sport} · projected stats and DFS points built from sportsbook player props")
if DEMO:
    st.info("Demo mode: made-up NFL odds. Add ODDS_API_KEY in your app's secrets to go live.")

tz = ZoneInfo("America/Chicago")
n = nonce(cfg["key"])
try:
    events, _, _ = fetch_lines(cfg["key"], n)
except Exception as e:
    st.error(str(e))
    st.stop()
now = datetime.now(timezone.utc)
events = sorted([e for e in events if now < event_time(e) <= now + timedelta(days=cfg["days"])],
                key=lambda e: e["commence_time"])
if not events:
    st.warning(f"No upcoming {sport} games with odds in the next {cfg['days']} days.")
    st.stop()


def game_label(e):
    a, h = e["away_team"].split()[-1], e["home_team"].split()[-1]
    return f"{a} @ {h} · {event_time(e).astimezone(tz):%a %-I:%M %p}"


labels = {game_label(e): e["id"] for e in events}
sel_store = st.session_state.setdefault("proj_sel", {})
saved = sel_store.get(sport, {"games": [], "markets": list(cfg["markets"])})
loaded_games = [g for g in saved["games"] if g in labels.values()]

gkey, mkey = f"proj_games_{sport}", f"proj_mk_{sport}"
if gkey not in st.session_state:
    st.session_state[gkey] = [k for k, v in labels.items() if v in loaded_games]
st.session_state[gkey] = [g for g in st.session_state[gkey] if g in labels]
if mkey not in st.session_state:
    st.session_state[mkey] = saved["markets"]


def _select_all():
    st.session_state[gkey] = list(labels)


with st.container(border=True):
    picked = st.multiselect("Games for your slate", list(labels), placeholder="Pick the games on your DFS slate",
                            key=gkey)
    c1, c2 = st.columns(2)
    c1.button("Select all games", width="stretch", key=f"proj_all_{sport}", on_click=_select_all)
    with st.expander("Markets to pull"):
        markets = st.multiselect("Markets", list(cfg["markets"]), format_func=lambda m: cfg["markets"][m][3],
                                 key=mkey, label_visibility="collapsed")
        st.caption("Each market costs about 1 credit per game. Stats without a market are estimated and "
                   "flagged in the Estimated column.")
    cost = len(markets) * len(picked)
    if c2.button(f"Load (~{cost} credits)", type="primary", disabled=not picked or not markets, width="stretch",
                 key=f"proj_load_{sport}"):
        sel_store[sport] = {"games": [labels[p] for p in picked], "markets": markets}
        st.rerun()
    if loaded_games and st.button("🔄 Refresh odds", width="stretch", key=f"proj_refresh_{sport}",
                                  help="Re-pulls props for the loaded games. Otherwise saved odds are reused for 3 hours."):
        bump_nonce(cfg["key"])
        st.rerun()

if not loaded_games:
    st.stop()

prop_events, oldest, errors = [], now, []
with st.spinner("Getting player props..."):
    for eid in loaded_games:
        try:
            ev, _, fetched = fetch_props(cfg["key"], eid, tuple(saved["markets"]), n)
            prop_events.append(ev)
            oldest = min(oldest, fetched)
        except Exception as e:
            errors.append(str(e))
for e in set(errors):
    st.error(e)

team_of, pos_of, abbr = {}, {}, {}
if sport == "NFL":
    abbr = TEAM_ABBR
    try:
        team_of, pos_of = nfl_roster()
    except Exception:
        st.warning("Couldn't load NFL rosters, so teams and positions are missing.")
elif sport == "NHL":
    abbr = NHL_ABBR
    loaded_events = [e for e in events if e["id"] in loaded_games]
    missing = []
    for t in {NHL_ABBR.get(x) for e in loaded_events for x in (e["home_team"], e["away_team"])}:
        if not t:
            continue
        try:
            team_of.update(nhl_roster(t))
        except Exception:
            missing.append(t)
    if missing:
        st.warning("Couldn't load NHL rosters for " + ", ".join(sorted(missing)) +
                   ". Those goalies get an even-game estimate for wins and goals against.")

df = P.project(sport, prop_events, events, saved["markets"], team_of, abbr)
if df.empty:
    st.warning("No props posted for these games yet. They usually appear the day before (midweek for NFL).")
    st.stop()
if sport == "NFL":
    df["pos_group"] = df["player"].map(lambda p: pos_of.get(P.norm_name(p), "")).replace("", np.nan).fillna(df["pos_group"])

st.caption(f"{len(df)} players · odds from {oldest.astimezone(tz):%a %-I:%M %p}")
filters = {"NFL": ["All", "QB", "RB", "WR", "TE"], "NHL": ["All", "Skater", "G"], "MLB": ["All", "Hitter", "Pitcher"]}
pos = None
if sport in filters:
    pos = st.segmented_control("Position", filters[sport], default="All", key=f"proj_pos_{sport}",
                               format_func=lambda x: {"Skater": "Skaters", "G": "Goalies", "Hitter": "Hitters",
                                                      "Pitcher": "Pitchers"}.get(x, x))
show_stats = st.toggle("Show projected stats", key="proj_stats")

view = df if pos in (None, "All") else df[df["pos_group"] == pos]
table = pd.DataFrame({"Player": view["player"], "Pos": view["pos_group"].fillna(""),
                      "Team": view["team"].fillna(""), "Game": view["game"],
                      "DK": view["dk"].round(1), "FD": view["fd"].round(1)})
if sport in ("NBA", "College Football"):
    table = table.drop(columns=["Pos"])
if not (table["Team"] != "").any():
    table = table.drop(columns=["Team"])
cfgcols = {}
if show_stats:
    probs = {"p_dd", "g_win", "win", "qs"}
    for col, name, dec in P.STAT_COLUMNS[sport]:
        if col == "team_pts" and not (view["team"] != "").any():
            continue
        if col in view and view[col].notna().any():
            table[name] = (view[col] * 100).round(0) if col in probs else view[col].round(dec)
            if col in probs:
                cfgcols[name] = st.column_config.NumberColumn(format="%.0f%%")
    table["Estimated"] = view["filled"].str.strip()
    table["Books"] = view["books"]
st.dataframe(table, hide_index=True, width="stretch", height=min(38 * len(table) + 40, 700), column_config=cfgcols)

csv = df.drop(columns=["event_id"], errors="ignore").round(3).to_csv(index=False).encode()
st.download_button("⬇️ Download CSV", csv, file_name=f"{choice.lower()}_projections_{now:%Y-%m-%d}.csv",
                   mime="text/csv")

with st.expander("ℹ️ How these are built"):
    st.markdown(
        "- Each book's over/under is de-vigged, then turned into the **average** that makes the over hit at that "
        "fair rate. The median across books becomes the projection.\n"
        "- Stats with no line are estimated (from the player's other lines and the game's implied totals) and "
        "listed in **Estimated** under projected stats.\n"
        "- **Football:** DK includes the +3 yardage bonuses; FD is half-PPR. **NBA:** DK includes double- and "
        "triple-double bonuses. **NHL:** DK includes the shots, blocks, points and hat-trick bonuses; goalies use "
        "the moneyline for wins and the other team's implied goals for goals against. **MLB:** hitters' singles / "
        "doubles / triples come from hits, total bases and homers; FD pitchers include quality-start odds.\n"
        "- Players with no props won't appear (no kickers, defenses or backup goalies). Fumbles, 2-point "
        "conversions and other rare stats are left out."
    )
