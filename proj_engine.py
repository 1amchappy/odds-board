"""Market-based projections for NFL, CFB, NBA, NHL and MLB.

Each sportsbook over/under is de-vigged, turned into the average that makes the over hit at that fair rate,
and the median across books becomes the projection. Stats with no line are estimated and flagged.
Pure functions (no Streamlit) so they can be tested on their own.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

ONE_SIDED_VIG = 0.07

# ---------------------------------------------------------------- scoring (DraftKings / FanDuel classic)
SCORING = {
    "football_dk": {"pass_yds": 0.04, "pass_td": 4, "ints": -1, "rush_yds": 0.1, "rec": 1.0, "rec_yds": 0.1, "td": 6},
    "football_fd": {"pass_yds": 0.04, "pass_td": 4, "ints": -1, "rush_yds": 0.1, "rec": 0.5, "rec_yds": 0.1, "td": 6},
    "nba_dk": {"pts": 1, "threes": 0.5, "reb": 1.25, "ast": 1.5, "stl": 2, "blk": 2, "tov": -0.5},
    "nba_fd": {"pts": 1, "reb": 1.2, "ast": 1.5, "stl": 3, "blk": 3, "tov": -1},
    "nhl_dk": {"goals": 8.5, "ast": 5, "sog": 1.5, "blk": 1.3},
    "nhl_fd": {"goals": 12, "ast": 8, "sog": 1.6, "blk": 1.6, "ppp": 0.5},
    "nhl_g_dk": {"win": 6, "saves": 0.7, "ga": -3.5, "so": 4, "otl": 2},
    "nhl_g_fd": {"win": 12, "saves": 0.8, "ga": -4, "so": 8},
    "mlb_h_dk": {"1b": 3, "2b": 5, "3b": 8, "hr": 10, "rbi": 2, "runs": 2, "bb": 2, "hbp": 2, "sb": 5},
    "mlb_h_fd": {"1b": 3, "2b": 6, "3b": 9, "hr": 12, "rbi": 3.5, "runs": 3.2, "bb": 3, "hbp": 3, "sb": 6},
    "mlb_p_dk": {"ip": 2.25, "k": 2, "win": 4, "er": -2, "h": -0.6, "bb": -0.6, "hbp": -0.6},
    "mlb_p_fd": {"ip": 3, "k": 3, "win": 6, "qs": 4, "er": -3},
}

# ---------------------------------------------------------------- markets per sport
# dist: gamma (yardage / points, long right tail), poisson (counts), anytime (yes-only "scores at least one"),
#       normal (pitcher outs)
FOOTBALL = {
    "player_pass_yds": ("pass_yds", "gamma", 0.25, "Pass yards"),
    "player_pass_tds": ("pass_td", "poisson", None, "Pass TDs"),
    "player_pass_interceptions": ("ints", "poisson", None, "Interceptions"),
    "player_rush_yds": ("rush_yds", "gamma", 0.50, "Rush yards"),
    "player_receptions": ("rec", "poisson", None, "Receptions"),
    "player_reception_yds": ("rec_yds", "gamma", 0.65, "Receiving yards"),
    "player_anytime_td": ("td", "anytime", None, "Anytime TD"),
}
NBA = {
    "player_points": ("pts", "gamma", 0.30, "Points"),
    "player_rebounds": ("reb", "poisson", None, "Rebounds"),
    "player_assists": ("ast", "poisson", None, "Assists"),
    "player_threes": ("threes", "poisson", None, "Threes"),
    "player_steals": ("stl", "poisson", None, "Steals"),
    "player_blocks": ("blk", "poisson", None, "Blocks"),
    "player_turnovers": ("tov", "poisson", None, "Turnovers"),
}
NHL = {
    "player_goal_scorer_anytime": ("goals", "anytime", None, "Anytime goal"),
    "player_points": ("pts", "poisson", None, "Points"),
    "player_assists": ("ast", "poisson", None, "Assists"),
    "player_shots_on_goal": ("sog", "poisson", None, "Shots on goal"),
    "player_blocked_shots": ("blk", "poisson", None, "Blocked shots"),
    "player_power_play_points": ("ppp", "poisson", None, "Power-play points"),
    "player_total_saves": ("saves", "poisson", None, "Goalie saves"),
}
MLB = {
    "batter_hits": ("hits", "poisson", None, "Hits"),
    "batter_total_bases": ("tb", "poisson", None, "Total bases"),
    "batter_home_runs": ("hr", "poisson", None, "Home runs"),
    "batter_rbis": ("rbi", "poisson", None, "RBIs"),
    "batter_runs_scored": ("runs", "poisson", None, "Runs"),
    "batter_walks": ("bb", "poisson", None, "Walks"),
    "batter_stolen_bases": ("sb", "poisson", None, "Stolen bases"),
    "pitcher_strikeouts": ("k", "poisson", None, "Pitcher strikeouts"),
    "pitcher_outs": ("outs", "normal", 3.5, "Pitcher outs"),
    "pitcher_earned_runs": ("er", "poisson", None, "Earned runs"),
    "pitcher_hits_allowed": ("h", "poisson", None, "Hits allowed"),
    "pitcher_walks": ("p_bb", "poisson", None, "Pitcher walks"),
    "pitcher_record_a_win": ("win", "yes", None, "Pitcher win"),
}

SPORTS = {
    "NFL": {"key": "americanfootball_nfl", "markets": FOOTBALL, "days": 7},
    "College Football": {"key": "americanfootball_ncaaf", "markets": FOOTBALL, "days": 7},
    "NBA": {"key": "basketball_nba", "markets": NBA, "days": 2},
    "NHL": {"key": "icehockey_nhl", "markets": NHL, "days": 2},
    "MLB": {"key": "baseball_mlb", "markets": MLB, "days": 2},
}


# ---------------------------------------------------------------- odds math
def to_prob(a):
    a = float(a)
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


def fair_over(over, under):
    if over is not None and under is not None:
        po, pu = to_prob(over), to_prob(under)
        return po / (po + pu)
    if over is not None:
        return to_prob(over) / (1 + ONE_SIDED_VIG)
    return 1 - to_prob(under) / (1 + ONE_SIDED_VIG)


def poisson_over(lam, line):
    if float(line).is_integer():
        return stats.poisson.sf(line, lam) / max(1 - stats.poisson.pmf(line, lam), 1e-9)
    return stats.poisson.sf(np.floor(line), lam)


def implied_mean(line, p, dist, param):
    p = float(np.clip(p, 0.02, 0.98))
    if dist in ("anytime",):
        return -np.log(1 - p)
    if dist == "yes":
        return p
    if dist == "poisson":
        return brentq(lambda lam: poisson_over(lam, line) - p, 1e-4, 200)
    if dist == "normal":
        return line + param * stats.norm.ppf(p)
    k = 1 / param ** 2
    return brentq(lambda m: stats.gamma.sf(line, k, scale=m / k) - p, 1e-3, line * 20 + 100)


def p_at_least_gamma(mean, x, cv):
    if not mean or mean != mean or mean <= 0:
        return 0.0
    k = 1 / cv ** 2
    return float(stats.gamma.sf(x, k, scale=mean / k))


def p_at_least_pois(lam, x):
    if not lam or lam != lam or lam <= 0:
        return 0.0
    return float(stats.poisson.sf(x - 1, lam))


def norm_name(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[^a-z ]", "", n.replace("-", " ").replace(".", ""))
    return " ".join(w for w in n.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


# ---------------------------------------------------------------- props -> consensus stat means
def consensus(prop_events, markets):
    """One row per game + player, one column per stat (median across books), plus how many books."""
    raw = []
    for g in prop_events:
        for b in g.get("bookmakers", []):
            for m in b.get("markets", []):
                if m["key"] not in markets:
                    continue
                for o in m["outcomes"]:
                    side = "over" if o["name"] in ("Over", "Yes") else "under" if o["name"] in ("Under", "No") else None
                    player = (o.get("description") or "").strip()
                    if side and player and "D/ST" not in player and "Defense" not in player:
                        raw.append({"event_id": g["id"], "book": b["key"], "market": m["key"], "player": player,
                                    "line": o.get("point", 0.5), "side": side, "price": o["price"]})
    raw = pd.DataFrame(raw)
    if raw.empty:
        return pd.DataFrame()
    pairs = raw.pivot_table(index=["event_id", "book", "market", "player", "line"], columns="side",
                            values="price", aggfunc="first").reset_index()
    for c in ("over", "under"):
        if c not in pairs:
            pairs[c] = np.nan
    pairs = pairs.astype({"over": "object", "under": "object"}).where(pairs.notna(), None)
    pairs["p"] = [fair_over(o, u) for o, u in zip(pairs["over"], pairs["under"])]
    pairs["stat"] = pairs["market"].map(lambda m: markets[m][0])
    pairs["mean"] = [implied_mean(l, p, markets[m][1], markets[m][2])
                     for l, p, m in zip(pairs["line"], pairs["p"], pairs["market"])]
    cons = pairs.groupby(["event_id", "player", "stat"]).agg(mean=("mean", "median"),
                                                             books=("book", "nunique")).reset_index()
    wide = cons.pivot_table(index=["event_id", "player"], columns="stat", values="mean").reset_index()
    books = cons.groupby(["event_id", "player"])["books"].max().reset_index()
    wide = wide.merge(books, on=["event_id", "player"])
    for st_, *_ in markets.values():
        if st_ not in wide:
            wide[st_] = np.nan
    wide.columns.name = None
    return wide


# ---------------------------------------------------------------- game context from game lines
def game_context(events):
    """Per game: home/away, total, fair home win probability, implied points for each side."""
    rows = []
    for g in events:
        tot, sp, wp = [], [], []
        for b in g.get("bookmakers", []):
            mk = {m["key"]: m["outcomes"] for m in b.get("markets", [])}
            if "totals" in mk and mk["totals"]:
                tot.append(mk["totals"][0]["point"])
            if "spreads" in mk:
                v = next((o["point"] for o in mk["spreads"] if o["name"] == g["home_team"]), None)
                if v is not None:
                    sp.append(v)
            if "h2h" in mk and len(mk["h2h"]) == 2:
                h = next((o["price"] for o in mk["h2h"] if o["name"] == g["home_team"]), None)
                a = next((o["price"] for o in mk["h2h"] if o["name"] != g["home_team"]), None)
                if h is not None and a is not None:
                    wp.append(fair_over(h, a))
        rows.append({"event_id": g["id"], "home": g["home_team"], "away": g["away_team"],
                     "total": float(np.median(tot)) if tot else np.nan,
                     "home_spread": float(np.median(sp)) if sp else np.nan,
                     "home_win": float(np.median(wp)) if wp else np.nan})
    ctx = pd.DataFrame(rows)
    if ctx.empty:
        return ctx
    # implied team points: spread-based where the spread means something (football, basketball);
    # hockey/baseball use win probability to split the total (their spreads are fixed run/puck lines)
    by_spread = (ctx["total"] - ctx["home_spread"]) / 2
    by_win = ctx["total"] * (0.5 + (ctx["home_win"].fillna(0.5) - 0.5) * 0.6)
    ctx["home_pts"] = np.where(ctx["home_spread"].abs() > 1.6, by_spread, by_win)
    ctx["home_pts"] = ctx["home_pts"].fillna(by_spread).fillna(by_win)
    ctx["away_pts"] = ctx["total"] - ctx["home_pts"]
    return ctx


def attach_team(df, ctx, team_of_player, abbr):
    """team / opp / implied team points, when we know the player's team (NFL rosters, NHL rosters)."""
    df = df.merge(ctx, on="event_id", how="left")
    df["team"] = df["player"].map(lambda p: team_of_player.get(norm_name(p), "")) if team_of_player else ""
    home_ab = df["home"].map(lambda t: abbr.get(t, t))
    away_ab = df["away"].map(lambda t: abbr.get(t, t))
    is_home = df["team"] == home_ab
    is_away = df["team"] == away_ab
    df.loc[~(is_home | is_away), "team"] = ""
    df["opp"] = np.where(is_home, away_ab, np.where(is_away, home_ab, ""))
    df["team_pts"] = np.where(is_home, df["home_pts"], np.where(is_away, df["away_pts"], df["total"] / 2))
    df["opp_pts"] = np.where(is_home, df["away_pts"], np.where(is_away, df["home_pts"], df["total"] / 2))
    df["win_prob"] = np.where(is_home, df["home_win"], np.where(is_away, 1 - df["home_win"], 0.5))
    short = lambda full, ab: ab if ab != full else str(full).split()[-1]
    df["game"] = [f"{short(a, aa)} @ {short(h, hh)}" for a, aa, h, hh in zip(df["away"], away_ab, df["home"], home_ab)]
    return df


def _fill(df, mask, col, values, label):
    mask = mask & df[col].isna()
    df.loc[mask, col] = np.asarray(values, dtype=float)[mask.to_numpy()] if np.ndim(values) else values
    df.loc[mask, "filled"] += label + " "


def _score(df, weights):
    f = df.reindex(columns=list(weights)).fillna(0)
    return sum(f[k] * w for k, w in weights.items())


# ---------------------------------------------------------------- per-sport models
def football(df, league_team_pts=22.5):
    df = df.copy()
    df["filled"] = ""
    factor = (df["team_pts"] / league_team_pts).fillna(1.0)
    scrim = df["rush_yds"].fillna(0) + df["rec_yds"].fillna(0)
    _fill(df, scrim > 0, "td", scrim / 150 * factor, "TD")
    qb = df["pass_yds"].notna()
    _fill(df, qb, "pass_td", df["pass_yds"] / 160 * factor, "pass TD")
    _fill(df, qb, "ints", pd.Series(0.7, index=df.index), "INT")
    df["pos_group"] = np.where(qb, "QB", "")
    df["dk"] = _score(df, SCORING["football_dk"])
    for s, x, cv in [("pass_yds", 300, 0.25), ("rush_yds", 100, 0.5), ("rec_yds", 100, 0.65)]:
        df["dk"] += 3 * np.array([p_at_least_gamma(m, x, cv) for m in df[s].fillna(0)])
    df["fd"] = _score(df, SCORING["football_fd"])
    return df


def nba(df):
    df = df.copy()
    df["filled"] = ""
    has = df["pts"].notna()
    pts, ast = df["pts"].fillna(0), df["ast"].fillna(0)
    _fill(df, has, "threes", 0.09 * pts, "3PM")
    _fill(df, has, "stl", 0.02 * pts + 0.08 * ast + 0.3, "STL")
    _fill(df, has, "blk", pd.Series(0.45, index=df.index), "BLK")
    _fill(df, has, "tov", 0.06 * pts + 0.15 * ast + 0.3, "TOV")
    _fill(df, has, "reb", 0.25 * pts + 1.0, "REB")
    _fill(df, has, "ast", 0.15 * pts + 0.5, "AST")
    # double-double / triple-double odds from each category's chance of reaching 10
    dd, td = [], []
    for r in df.itertuples():
        ps = [p_at_least_gamma(r.pts, 10, 0.30)] + [p_at_least_pois(getattr(r, c), 10) for c in ("reb", "ast", "stl", "blk")]
        dist = np.array([1.0])
        for p in ps:
            dist = np.convolve(dist, [1 - p, p])
        dd.append(dist[2:].sum())
        td.append(dist[3:].sum())
    df["p_dd"], df["p_td"] = dd, td
    df["dk"] = _score(df, SCORING["nba_dk"]) + 1.5 * df["p_dd"] + 3 * df["p_td"]
    df["fd"] = _score(df, SCORING["nba_fd"])
    df["pos_group"] = ""
    return df


def nhl(df):
    df = df.copy()
    df["filled"] = ""
    goalie = df["saves"].notna()
    sk = ~goalie
    g = df["goals"]
    _fill(df, sk & df["pts"].notna() & g.notna(), "ast", (df["pts"] - g).clip(lower=0.03), "AST")
    _fill(df, sk & g.notna(), "ast", 1.2 * g.fillna(0) + 0.05, "AST")
    _fill(df, sk & df["pts"].notna() & g.isna(), "goals", 0.3 * df["pts"], "G")
    _fill(df, sk & df["pts"].notna(), "ast", (df["pts"] - df["goals"]).clip(lower=0.03), "AST")
    _fill(df, sk & df["ast"].notna(), "goals", pd.Series(0.1, index=df.index), "G")
    _fill(df, sk, "pts", df["goals"].fillna(0) + df["ast"].fillna(0), "PTS")
    _fill(df, sk, "sog", 6 * df["goals"].fillna(0.1) + 0.8, "SOG")
    _fill(df, sk, "blk", pd.Series(0.8, index=df.index), "BLK")
    _fill(df, sk, "ppp", 0.3 * df["pts"].fillna(0), "PPP")
    # skaters
    dk = _score(df, SCORING["nhl_dk"])
    bonus = np.array([3 * (p_at_least_pois(r.goals, 3) + p_at_least_pois(r.sog, 5) + p_at_least_pois(r.blk, 3)
                           + p_at_least_pois(r.pts, 3)) for r in df.itertuples()])
    fd = _score(df, SCORING["nhl_fd"])
    # goalies: win chance from the moneyline, goals against from the other team's implied goals
    win = df["win_prob"].fillna(0.5)
    ga = (df["opp_pts"].fillna(3.0) * 0.92).clip(lower=0.5)       # ~8% of goals go into empty nets
    df["g_win"], df["g_ga"] = win, ga
    df["g_so"] = np.exp(-ga) * 0.97
    df["g_otl"] = (1 - win) * 0.22
    df["g_35"] = [p_at_least_pois(s, 35) for s in df["saves"].fillna(0)]
    gdk = 6 * win + 0.7 * df["saves"].fillna(0) - 3.5 * ga + 4 * df["g_so"] + 2 * df["g_otl"] + 3 * df["g_35"]
    gfd = 12 * win + 0.8 * df["saves"].fillna(0) - 4 * ga + 8 * df["g_so"]
    df["dk"] = np.where(goalie, gdk, dk + bonus)
    df["fd"] = np.where(goalie, gfd, fd)
    df.loc[goalie & (df["team"] == ""), "filled"] += "team? "
    df["pos_group"] = np.where(goalie, "G", "Skater")
    for c in ("goals", "ast", "pts", "sog", "blk", "ppp"):
        df.loc[goalie, c] = np.nan
    for c in ("g_win", "g_ga"):
        df.loc[sk, c] = np.nan
    return df


def mlb(df):
    """Hitters and pitchers are separate rows (a two-way player shows up twice)."""
    df = df.copy()
    hit_cols = ["hits", "tb", "hr", "rbi", "runs", "bb", "sb"]
    pit_cols = ["k", "outs", "er", "h", "p_bb", "win"]
    hitters = df[df[hit_cols].notna().any(axis=1)].copy()
    pitchers = df[df[pit_cols].notna().any(axis=1)].copy()

    out = []
    if len(hitters):
        h = hitters.drop(columns=pit_cols)
        h["filled"] = ""
        tp = h["team_pts"].fillna(4.5)
        _fill(h, h["hits"].notna(), "tb", 1.6 * h["hits"], "TB")
        _fill(h, h["tb"].notna(), "hits", h["tb"] / 1.6, "H")
        _fill(h, h["hits"].notna(), "hr", 0.12 * h["hits"], "HR")
        _fill(h, h["hits"].notna(), "rbi", tp / 9 * 1.0, "RBI")
        _fill(h, h["hits"].notna(), "runs", tp / 9 * 1.05, "R")
        _fill(h, h["hits"].notna(), "bb", pd.Series(0.33, index=h.index), "BB")
        _fill(h, h["hits"].notna(), "sb", pd.Series(0.05, index=h.index), "SB")
        h["hbp"] = 0.04
        hits, tb, hr = h["hits"].fillna(0), h["tb"].fillna(0), h["hr"].fillna(0)
        extra = (tb - hits - 3 * hr).clip(lower=0)          # = doubles + 2 x triples
        xb = extra / 1.08                                    # doubles + triples, ~8% of them triples
        h["2b"], h["3b"] = 0.92 * xb, 0.08 * xb
        h["1b"] = (hits - xb - hr).clip(lower=0)
        h["dk"] = _score(h, SCORING["mlb_h_dk"])
        h["fd"] = _score(h, SCORING["mlb_h_fd"])
        h["pos_group"] = "Hitter"
        out.append(h)
    if len(pitchers):
        p = pitchers.drop(columns=hit_cols)
        p["filled"] = ""
        _fill(p, pd.Series(True, index=p.index), "outs", pd.Series(16.0, index=p.index), "IP")
        p["ip"] = p["outs"] / 3
        _fill(p, p["ip"].notna(), "er", p["ip"] * p["opp_pts"].fillna(4.5) / 9, "ER")
        _fill(p, p["ip"].notna(), "h", p["ip"] * 0.9, "H")
        _fill(p, p["ip"].notna(), "p_bb", p["ip"] * 0.33, "BB")
        _fill(p, p["ip"].notna(), "k", p["ip"] * 1.0, "K")
        _fill(p, p["ip"].notna(), "win", p["win_prob"].fillna(0.5) * 0.6, "W")
        p["hbp"] = 0.3
        p["qs"] = [stats.norm.sf(17.5, o, 3.5) * stats.poisson.cdf(3, e) for o, e in zip(p["outs"], p["er"])]
        p["dk"] = _score(p.rename(columns={"p_bb": "bb"}), SCORING["mlb_p_dk"])
        p["fd"] = _score(p, SCORING["mlb_p_fd"])
        p["pos_group"] = "Pitcher"
        out.append(p)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


MODELS = {"NFL": football, "College Football": football, "NBA": nba, "NHL": nhl, "MLB": mlb}

# stat columns to show per sport: (column, label, decimals)
STAT_COLUMNS = {
    "NFL": [("pass_yds", "Pass Yds", 1), ("pass_td", "Pass TD", 2), ("ints", "INT", 2), ("rush_yds", "Rush Yds", 1),
            ("rec", "Rec", 1), ("rec_yds", "Rec Yds", 1), ("td", "TD", 2), ("team_pts", "Team Total", 1)],
    "NBA": [("pts", "Pts", 1), ("reb", "Reb", 1), ("ast", "Ast", 1), ("threes", "3PM", 1), ("stl", "Stl", 2),
            ("blk", "Blk", 2), ("tov", "TO", 2), ("p_dd", "Dbl-Dbl %", 2)],
    "NHL": [("goals", "G", 2), ("ast", "A", 2), ("sog", "SOG", 1), ("blk", "Blk", 1), ("ppp", "PPP", 2),
            ("saves", "Saves", 1), ("g_win", "Win %", 2), ("g_ga", "GA", 2)],
    "MLB": [("hits", "H", 2), ("tb", "TB", 2), ("hr", "HR", 2), ("rbi", "RBI", 2), ("runs", "R", 2), ("sb", "SB", 2),
            ("k", "K", 1), ("ip", "IP", 1), ("er", "ER", 2), ("win", "Win %", 2), ("qs", "QS %", 2)],
}
STAT_COLUMNS["College Football"] = STAT_COLUMNS["NFL"]


def project(sport, prop_events, events, markets, team_of_player=None, abbr=None):
    cfg = SPORTS[sport]
    mk = {k: v for k, v in cfg["markets"].items() if k in markets}
    wide = consensus(prop_events, mk)
    if wide.empty:
        return wide
    for st_, *_ in cfg["markets"].values():
        if st_ not in wide:
            wide[st_] = np.nan
    df = attach_team(wide, game_context(events), team_of_player or {}, abbr or {})
    df = MODELS[sport](df)
    return df.sort_values("dk", ascending=False).reset_index(drop=True)
