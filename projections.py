"""Projections: turn NFL player props into projected stats and DraftKings / FanDuel points."""
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from scipy.optimize import brentq

from common import (DEMO, SPORTS, TEAM_ABBR, bump_nonce, event_time, fair_over_prob, fetch_lines, fetch_props,
                    nonce, short_team)

SPORT = "NFL"
SPORT_KEY, PROP_MARKETS = SPORTS[SPORT]

# ---------------------------------------------------------------- scoring + model assumptions
DK = {"pass_yds": 0.04, "pass_td": 4, "ints": -1, "rush_yds": 0.1, "rec": 1.0, "rec_yds": 0.1, "td": 6}
DK_BONUS = {"pass_yds": 300, "rush_yds": 100, "rec_yds": 100}          # +3 each
FD = {"pass_yds": 0.04, "pass_td": 4, "ints": -1, "rush_yds": 0.1, "rec": 0.5, "rec_yds": 0.1, "td": 6}

STAT_SPECS = {   # how each prop becomes a projection (gamma = yardage with a long right tail)
    "player_pass_yds":           {"stat": "pass_yds", "dist": "gamma", "cv": 0.25},
    "player_pass_tds":           {"stat": "pass_td",  "dist": "poisson"},
    "player_pass_interceptions": {"stat": "ints",     "dist": "poisson"},
    "player_rush_yds":           {"stat": "rush_yds", "dist": "gamma", "cv": 0.50},
    "player_receptions":         {"stat": "rec",      "dist": "poisson"},
    "player_reception_yds":      {"stat": "rec_yds",  "dist": "gamma", "cv": 0.55},
    "player_anytime_td":         {"stat": "td",       "dist": "anytime"},
}
CV = {"pass_yds": 0.25, "rush_yds": 0.50, "rec_yds": 0.55}
LEAGUE_AVG_TEAM_TOTAL = 22.5
YDS_PER_SCRIMMAGE_TD = 150    # used only when a player has no TD line
PASS_YDS_PER_TD = 160         # used only when a QB has no pass TD line
DEFAULT_QB_INTS = 0.7         # used only when a QB has no interception line
STATS = ["pass_yds", "pass_td", "ints", "rush_yds", "rec", "rec_yds", "td"]


def poisson_over_prob(lam, line):
    if float(line).is_integer():
        return stats.poisson.sf(line, lam) / max(1 - stats.poisson.pmf(line, lam), 1e-9)
    return stats.poisson.sf(np.floor(line), lam)


def implied_mean(line, p_over, spec):
    """The average that makes P(over the line) equal the fair probability."""
    p = float(np.clip(p_over, 0.02, 0.98))
    if spec["dist"] == "anytime":
        return -np.log(1 - p)
    if spec["dist"] == "poisson":
        return brentq(lambda lam: poisson_over_prob(lam, line) - p, 1e-4, 60)
    k = 1 / spec["cv"] ** 2
    return brentq(lambda m: stats.gamma.sf(line, k, scale=m / k) - p, 1e-3, line * 20 + 100)


def prob_at_least(mean, threshold, cv):
    if not mean or mean <= 0:
        return 0.0
    k = 1 / cv ** 2
    return float(stats.gamma.sf(threshold, k, scale=mean / k))


def norm_name(n):
    n = re.sub(r"[^a-z ]", "", str(n).lower().replace("-", " "))
    return " ".join(w for w in n.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def load_roster():
    """Current NFL rosters (team + position for every player), refreshed twice a day."""
    import nflreadpy as nfl
    now = datetime.now()
    season = now.year if now.month >= 8 else now.year - 1
    r = nfl.load_rosters([season]).to_pandas()
    r = r[r["position"].isin(["QB", "RB", "WR", "TE", "FB"])].copy()
    r["key"] = r["full_name"].map(norm_name)
    return r.sort_values("week").drop_duplicates("key", keep="last")[["key", "team", "position"]]


def team_totals(events):
    rows = []
    for g in events:
        for b in g.get("bookmakers", []):
            mk = {m["key"]: m["outcomes"] for m in b["markets"]}
            for team, opp in [(g["home_team"], g["away_team"]), (g["away_team"], g["home_team"])]:
                row = {"event_id": g["id"], "team": TEAM_ABBR.get(team, team), "opp": TEAM_ABBR.get(opp, opp)}
                if "spreads" in mk:
                    row["spread"] = next((o["point"] for o in mk["spreads"] if o["name"] == team), np.nan)
                if "totals" in mk:
                    row["total"] = mk["totals"][0]["point"]
                rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty or "spread" not in t or "total" not in t:
        return pd.DataFrame(columns=["event_id", "team", "opp", "implied_total"])
    t = t.groupby(["event_id", "team", "opp"], as_index=False)[["spread", "total"]].median()
    t["implied_total"] = (t["total"] - t["spread"]) / 2
    return t


def build_projections(prop_events, teams, roster):
    raw = []
    for g in prop_events:
        for b in g.get("bookmakers", []):
            for m in b["markets"]:
                if m["key"] not in STAT_SPECS:
                    continue
                for o in m["outcomes"]:
                    side = "over" if o["name"] in ("Over", "Yes") else "under" if o["name"] in ("Under", "No") else None
                    player = o.get("description") or ""
                    if side and player and "D/ST" not in player and "Defense" not in player:
                        raw.append({"event_id": g["id"], "book": b["key"], "market": m["key"], "player": player,
                                    "line": o.get("point", 0.5), "side": side, "price": o["price"]})
    raw = pd.DataFrame(raw)
    if raw.empty:
        return pd.DataFrame()

    pairs = raw.pivot_table(index=["event_id", "book", "market", "player", "line"], columns="side",
                            values="price", aggfunc="first").reset_index()
    for col in ("over", "under"):
        if col not in pairs:
            pairs[col] = np.nan
    pairs = pairs.astype({"over": "object", "under": "object"}).where(pairs.notna(), None)
    pairs["p_over"] = [fair_over_prob(o, u) for o, u in zip(pairs["over"], pairs["under"])]
    pairs["stat"] = pairs["market"].map(lambda m: STAT_SPECS[m]["stat"])
    pairs["mean"] = [implied_mean(l, p, STAT_SPECS[m]) for l, p, m in
                     zip(pairs["line"], pairs["p_over"], pairs["market"])]

    cons = pairs.groupby(["event_id", "player", "stat"]).agg(mean=("mean", "median"),
                                                             books=("book", "nunique")).reset_index()
    proj = cons.pivot_table(index=["event_id", "player"], columns="stat", values="mean").reset_index()
    books = cons.groupby(["event_id", "player"])["books"].max().reset_index()
    proj = proj.merge(books, on=["event_id", "player"])
    for s in STATS:
        if s not in proj:
            proj[s] = np.nan

    # team + position from rosters, then the team's implied total for this game
    proj["key"] = proj["player"].map(norm_name)
    if roster is not None:
        proj = proj.merge(roster, on="key", how="left")
    else:
        proj["team"], proj["position"] = np.nan, np.nan
    proj = proj.drop(columns="key").merge(teams[["event_id", "team", "opp", "implied_total"]],
                                          on=["event_id", "team"], how="left")

    # fill gaps, scaled by how many points the team is expected to score
    proj["filled"] = ""
    factor = (proj["implied_total"] / LEAGUE_AVG_TEAM_TOTAL).fillna(1.0)

    def fill(mask, col, values, label):
        proj.loc[mask, col] = values[mask]
        proj.loc[mask, "filled"] += label + " "

    scrimmage = proj["rush_yds"].fillna(0) + proj["rec_yds"].fillna(0)
    fill(proj["td"].isna() & (scrimmage > 0), "td", scrimmage / YDS_PER_SCRIMMAGE_TD * factor, "TD")
    is_qb = proj["pass_yds"].notna()
    fill(is_qb & proj["pass_td"].isna(), "pass_td", proj["pass_yds"] / PASS_YDS_PER_TD * factor, "pass TD")
    fill(is_qb & proj["ints"].isna(), "ints", pd.Series(DEFAULT_QB_INTS, index=proj.index), "INT")
    proj.loc[is_qb & proj["position"].isna(), "position"] = "QB"

    # fantasy points (DK bonuses use the chance of reaching 300 / 100 yards)
    f = proj[STATS].fillna(0)
    proj["dk"] = sum(f[s] * w for s, w in DK.items())
    for s, threshold in DK_BONUS.items():
        proj["dk"] += 3 * np.array([prob_at_least(m, threshold, CV[s]) for m in f[s]])
    proj["fd"] = sum(f[s] * w for s, w in FD.items())
    return proj.sort_values("dk", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- page
st.title("📊 Projections")
st.caption("NFL · projected stats and DFS points built from sportsbook player props")
if DEMO:
    st.info("Demo mode: made-up odds. Add ODDS_API_KEY in your app's secrets to go live.")

tz = ZoneInfo("America/Chicago")
n = nonce(SPORT)
try:
    events, _, _ = fetch_lines(SPORT_KEY, n)
except Exception as e:
    st.error(str(e))
    st.stop()
now = datetime.now(timezone.utc)
events = sorted([e for e in events if now < event_time(e) <= now + timedelta(days=7)],
                key=lambda e: e["commence_time"])
if not events:
    st.warning("No upcoming NFL games in the next 7 days.")
    st.stop()


def game_label(e):
    return f"{short_team(e['away_team'])} @ {short_team(e['home_team'])} · {event_time(e).astimezone(tz):%a %-I:%M %p}"


labels = {game_label(e): e["id"] for e in events}
st.session_state.setdefault("proj_games", [])
loaded = [g for g in st.session_state.proj_games if g in labels.values()]

with st.container(border=True):
    picked = st.multiselect("Games for your slate", list(labels), default=[k for k, v in labels.items() if v in loaded],
                            placeholder="Pick the games on your DFS slate")
    cost = len(PROP_MARKETS) * len(picked)
    c1, c2 = st.columns(2)
    if c1.button(f"Load projections (~{cost} credits)", type="primary", disabled=not picked, width="stretch"):
        st.session_state.proj_games = [labels[p] for p in picked]
        st.rerun()
    if c2.button("🔄 Refresh odds", disabled=not loaded, width="stretch",
                 help="Re-pulls props for the loaded games. Otherwise saved odds are reused for 3 hours."):
        bump_nonce(SPORT)
        st.rerun()
    st.caption("Saved odds are reused, so loading the same games again within 3 hours costs nothing.")

if not loaded:
    st.stop()

prop_events, oldest = [], now
with st.spinner("Getting player props..."):
    for eid in loaded:
        try:
            ev, _, fetched = fetch_props(SPORT_KEY, eid, tuple(PROP_MARKETS), n)
            prop_events.append(ev)
            oldest = min(oldest, fetched)
        except Exception as e:
            st.error(str(e))

try:
    roster = load_roster()
except Exception:
    roster = None
    st.warning("Couldn't load rosters, so teams and positions are missing and gap-filling is less accurate.")

proj = build_projections(prop_events, team_totals(events), roster)
if proj.empty:
    st.warning("No props posted for these games yet. NFL props usually appear midweek.")
    st.stop()

st.caption(f"{len(proj)} players · odds from {oldest.astimezone(tz):%a %-I:%M %p}")
pos = st.segmented_control("Position", ["All", "QB", "RB", "WR", "TE"], default="All")
show_stats = st.toggle("Show projected stats")

view = proj if pos in (None, "All") else proj[proj["position"] == pos]
table = pd.DataFrame({
    "Player": view["player"],
    "Pos": view["position"].fillna("?"),
    "Team": view["team"].fillna("?"),
    "Opp": view["opp"].fillna(""),
    "DK": view["dk"].round(1),
    "FD": view["fd"].round(1),
})
if show_stats:
    for col, name in [("pass_yds", "Pass Yds"), ("pass_td", "Pass TD"), ("ints", "INT"), ("rush_yds", "Rush Yds"),
                      ("rec", "Rec"), ("rec_yds", "Rec Yds"), ("td", "TD"), ("implied_total", "Team Total")]:
        table[name] = view[col].round(1 if col not in ("pass_td", "ints", "td") else 2)
    table["Estimated"] = view["filled"].str.strip()
    table["Books"] = view["books"]
st.dataframe(table, hide_index=True, width="stretch", height=min(38 * len(table) + 40, 700))

csv = proj.drop(columns=["event_id"]).round(3).to_csv(index=False).encode()
st.download_button("⬇️ Download CSV", csv, file_name=f"nfl_projections_{now:%Y-%m-%d}.csv", mime="text/csv")

with st.expander("ℹ️ How these are built"):
    st.markdown(
        "- Each book's over/under is de-vigged, then turned into the **average** that makes the over hit at that "
        "fair rate. The median across books becomes the projection.\n"
        "- **DK** includes the +3 bonuses for 300 passing / 100 rushing / 100 receiving yards, weighted by the "
        "chance of reaching them. **FD** is half-PPR with no bonuses.\n"
        "- When a player has no line for a stat (often TDs or a QB's interceptions), it's estimated from league "
        "rates scaled by his team's implied total. The **Estimated** column (in projected stats) shows which.\n"
        "- Players with no props at all won't appear. Fumbles and 2-point conversions are left out."
    )
