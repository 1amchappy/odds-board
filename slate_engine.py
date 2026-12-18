"""Slate Lab engine: read Sim Savant + DraftKings/FanDuel files, find the core, build lineups, sim small fields.

Pure functions only (no Streamlit), so everything here can be tested on its own.
"""
import csv
import io
import itertools
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

CAPTAIN = re.compile(r"^(CPT|CPTN|CAPTAIN|MVP)$", re.I)
FLEX_WORDS = {"UTIL", "FLEX", "FLX", "ANYFLEX"}
ROLE_WORDS = {"CPT": "CPT", "CPTN": "CPT", "CAPTAIN": "CPT", "MVP": "MVP", "STAR": "STAR", "PRO": "PRO"}


def slot_role(slot):
    """Single-game bonus spots: 'MVP - 1.5X Points' -> 'MVP', 'CPT' -> 'CPT'; regular spots -> None."""
    w = re.split(r"[\s\-]+", str(slot).strip())[0].upper()
    return ROLE_WORDS.get(w)


def is_showdown(slots):
    return any(slot_role(x) for x in slots)


def base_of(pid):
    """'MVP:137993-85607' -> '137993-85607' (the player, whatever spot he's in)."""
    return str(pid).split(":", 1)[1] if re.match(r"^(CPT|MVP|STAR|PRO):", str(pid)) else str(pid)


def bases(ids):
    return {base_of(i) for i in ids}

# salary caps and per-team limits by site and sport (sport is inferred from the roster slots)
CAPS = {("FanDuel", "NBA"): 60000, ("FanDuel", "NHL"): 55000, ("FanDuel", "NFL"): 60000, ("FanDuel", "MLB"): 35000,
        ("DraftKings", "NBA"): 50000, ("DraftKings", "NHL"): 50000, ("DraftKings", "NFL"): 50000,
        ("DraftKings", "MLB"): 50000}
MAX_PER_TEAM = {"FanDuel": 4, "DraftKings": 8}   # DK has no real limit on classic slates

# outcome model per sport: cv = how wide a player's outcomes are relative to his projection,
# team / game = how much teammates / players in the same game move together (0 = independent)
SPORT_MODEL = {
    "NBA": {"cv": 0.28, "team": 0.03, "game": 0.12},
    "NHL": {"cv": 0.80, "team": 0.25, "game": 0.05},
    "NFL": {"cv": 0.50, "team": 0.20, "game": 0.08},
    "MLB": {"cv": 0.90, "team": 0.25, "game": 0.03},
}


# ---------------------------------------------------------------- reading files
def read_rows(data):
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, (bytes, bytearray)) else data
    return [r for r in csv.reader(io.StringIO(text))]


def num(x):
    try:
        v = float(str(x).replace("%", "").replace("$", "").replace(",", "").strip())
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def norm_name(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[^a-z ]", "", n.replace("-", " ").replace(".", ""))
    return " ".join(w for w in n.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def detect_kind(rows):
    if not rows:
        return None
    h = [x.strip() for x in rows[0]]
    near = rows[:80]
    if h and h[0] == "entry_id" or any("Player ID + Player Name" in [c.strip() for c in r] for r in near):
        return "fd_entries"
    if h and h[0] == "Entry ID" or any("Name + ID" in [c.strip() for c in r] for r in near):
        return "dk_entries"
    if "DFS ID" in h and "Name" in h and any(x == "Proj" or x.endswith(" Proj") for x in h):
        return "projections"
    if "Proj" in h and h.index("Proj") > 1 and "Salary" in h:
        return "lineups"
    return None


def load_projections(rows):
    """Main slates: one row per player. Single-game slates (MVP / Captain columns): one row per player per
    role, e.g. Brock Purdy (UTIL) and MVP:Brock Purdy, each with its own projection, ownership and salary."""
    h = [x.strip() for x in rows[0]]
    col = {x: i for i, x in enumerate(h)}
    iN, iI = col["Name"], col["DFS ID"]
    prefixes = [x[:-5] for x in h if x.endswith(" Proj")]
    roles = [p for p in prefixes if ROLE_WORDS.get(p.upper())]
    out = []
    if not roles:
        for r in rows[1:]:
            pid = str(r[iI]).strip() if len(r) > iI else ""
            if not pid:
                continue
            g = lambda k: num(r[col[k]]) if k in col and len(r) > col[k] else None
            out.append({"id": pid, "base": pid, "role": None, "mult": 1.0, "name": r[iN].strip(),
                        "proj": g("Proj") or 0.0, "own": g("Own"), "salary": g("Salary")})
        return pd.DataFrame(out).drop_duplicates("id")
    flex = next((p for p in prefixes if p.upper() in FLEX_WORDS), None) or \
        next(p for p in prefixes if p not in roles)
    for r in rows[1:]:
        pid = str(r[iI]).strip() if len(r) > iI else ""
        if not pid:
            continue
        g = lambda k: num(r[col[k]]) if k in col and len(r) > col[k] else None
        name = r[iN].strip()
        fp = g(f"{flex} Proj") or 0.0
        out.append({"id": pid, "base": pid, "role": None, "mult": 1.0, "name": name, "proj": fp,
                    "own": g(f"{flex} Own"), "salary": g(f"{flex} Salary")})
        for ro in roles:
            key = ROLE_WORDS[ro.upper()]
            rp = g(f"{ro} Proj") or 0.0
            out.append({"id": f"{key}:{pid}", "base": pid, "role": key, "mult": np.nan, "name": f"{name} ({ro})",
                        "proj": rp, "own": g(f"{ro} Own"), "salary": g(f"{ro} Salary")})
    df = pd.DataFrame(out).drop_duplicates("id")
    # each bonus spot's multiplier, read from the projections (1.5x for MVP / Captain)
    fl = df[df["role"].isna()].set_index("base")["proj"]
    for key in df["role"].dropna().unique():
        rr = df[df["role"] == key]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (rr["proj"].to_numpy() / fl.reindex(rr["base"]).to_numpy())
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        df.loc[df["role"] == key, "mult"] = float(np.median(ratio)) if len(ratio) else 1.5
    return df


def _cell_id(v):
    v = str(v).strip()
    m = re.match(r"^(\d+-\d+):", v)                 # FanDuel "138145-55062:Nikola Jokic"
    if m:
        return m.group(1)
    m = re.search(r"\((\d+)\)\s*$", v)              # DraftKings "Name (12345)"
    return m.group(1) if m else v


def load_lineups(rows):
    """Sim Savant universe or selected-lineups export: roster slots first, then Proj and the sim columns.
    On single-game slates the bonus spot (MVP / CPT) is stored as 'MVP:<id>'."""
    h = [x.strip() for x in rows[0]]
    ip = h.index("Proj")
    slots = [re.sub(r"\.\d+$", "", s) for s in h[:ip]]
    roles = [slot_role(x) for x in slots]

    def col(pred):
        return next((i for i, x in enumerate(h) if pred(x)), None)

    cols = {"proj": ip, "own": col(lambda x: x == "Own"), "salary": col(lambda x: x == "Salary"),
            "top1": col(lambda x: re.match(r"^top 1%", x, re.I)), "roi": col(lambda x: x == "ROI"),
            "p90": col(lambda x: x == "P90"), "p10": col(lambda x: x == "P10"),
            "savant": col(lambda x: x == "Savant Score"),
            "stack": col(lambda x: x in ("Stack", "Primary"))}
    recs = []
    for r in rows[1:]:
        if len(r) < ip:
            continue
        ids = [_cell_id(v) for v in r[:ip]]
        if any(not x for x in ids):
            continue
        ids = [f"{ro}:{x}" if ro else x for ro, x in zip(roles, ids)]
        rec = {"ids": tuple(ids)}
        for k, i in cols.items():
            if i is None or len(r) <= i:
                continue
            rec[k] = r[i] if k == "stack" else num(r[i])
        recs.append(rec)
    return slots, pd.DataFrame(recs)


def _parse_roster_pos(s, slot_names):
    """'SF/PF/G/F/F/C/UTIL' -> ['SF','PF','G/F','F/C','UTIL'] (slot names can contain '/')."""
    toks = [t.strip() for t in str(s).split("/") if t.strip()]
    out, i = [], 0
    while i < len(toks):
        pair = f"{toks[i]}/{toks[i + 1]}" if i + 1 < len(toks) else None
        if pair in slot_names:
            out.append(pair)
            i += 2
        else:
            if toks[i] in slot_names:
                out.append(toks[i])
            i += 1
    return sorted(set(out))


def _find_pool(rows, marker):
    for ri, r in enumerate(rows[:80]):
        cells = [c.strip() for c in r]
        if marker in cells:
            return ri, cells.index(marker), cells
    raise ValueError(f"Couldn't find the player list in the entries file (no '{marker}' column).")


def load_fd_entries(rows):
    h = [x.strip() for x in rows[0]]
    i0 = h.index("entry_fee") + 1
    i1 = next((i for i in range(i0, len(h)) if h[i] in ("", "Instructions")), len(h))
    slots = h[i0:i1]
    entries = [{"entry_id": r[0].strip(), "contest_id": r[1].strip(), "contest_name": r[2].strip(),
                "entry_fee": r[3].strip()} for r in rows[1:] if r and r[0].strip()]
    ri, c0, hdr = _find_pool(rows, "Player ID + Player Name")
    names = set(slots)
    g = {k: hdr.index(k) for k in ("Id", "Position", "Nickname", "Salary", "Game", "Team", "Opponent",
                                   "Injury Indicator", "Roster Position") if k in hdr}
    pool = []
    for r in rows[ri + 1:]:
        if len(r) <= g["Id"] or not r[g["Id"]].strip():
            continue
        pool.append({"id": r[g["Id"]].strip(), "name": r[g["Nickname"]].strip(), "pos": r[g["Position"]].strip(),
                     "salary_site": num(r[g["Salary"]]), "game": r[g["Game"]].strip(), "team": r[g["Team"]].strip(),
                     "injury": r[g["Injury Indicator"]].strip() if "Injury Indicator" in g else "",
                     "elig": _parse_roster_pos(r[g["Roster Position"]], names) if "Roster Position" in g
                     else _parse_roster_pos(r[g["Position"]] + "/UTIL", names)})
    return {"site": "FanDuel", "slots": slots, "entries": pd.DataFrame(entries), "pool": pd.DataFrame(pool),
            "header": rows[0], "rows": rows}


def load_dk_entries(rows):
    h = [x.strip() for x in rows[0]]
    i0 = h.index("Entry Fee") + 1
    i1 = next((i for i in range(i0, len(h)) if h[i] in ("", "Instructions")), len(h))
    slots = h[i0:i1]
    entries = [{"entry_id": r[0].strip(), "contest_name": r[1].strip(), "contest_id": r[2].strip(),
                "entry_fee": r[3].strip()} for r in rows[1:] if r and r[0].strip() and r[0].strip()[0].isdigit()]
    ri, c0, hdr = _find_pool(rows, "Name + ID")
    names = set(slots)
    g = {k: hdr.index(k) for k in ("ID", "Name", "Position", "Roster Position", "Salary", "Game Info", "TeamAbbrev")
         if k in hdr}
    pool = []
    for r in rows[ri + 1:]:
        if len(r) <= g["ID"] or not r[g["ID"]].strip():
            continue
        game = r[g["Game Info"]].split(" ")[0] if "Game Info" in g else ""
        pool.append({"id": r[g["ID"]].strip(), "name": r[g["Name"]].strip(), "pos": r[g["Position"]].strip(),
                     "salary_site": num(r[g["Salary"]]), "game": game, "team": r[g["TeamAbbrev"]].strip(),
                     "injury": "", "elig": _parse_roster_pos(r[g["Roster Position"]], names)})
    return {"site": "DraftKings", "slots": slots, "entries": pd.DataFrame(entries), "pool": pd.DataFrame(pool),
            "header": rows[0], "rows": rows}


def infer_sport(slots, pool=None):
    s = set(slots)
    if "PG" in s or "G/F" in s:
        return "NBA"
    if "QB" in s:
        return "NFL"
    if "W" in s or "D" in s:
        return "NHL"
    if "P" in s or "1B" in s or "SP" in s:
        return "MLB"
    pos = set(pool["pos"]) if pool is not None and "pos" in pool else set()   # single-game: use positions
    if pos & {"QB", "RB", "WR", "TE"}:
        return "NFL"
    if pos & {"PG", "SG", "SF", "PF"}:
        return "NBA"
    if pos & {"W", "LW", "RW"}:
        return "NHL"
    if pos & {"SS", "OF", "1B", "2B", "3B", "SP", "RP"}:
        return "MLB"
    return "NBA"


def build_players(proj, entries):
    """Join Sim Savant projections to the site's player list (positions, teams, games, site IDs)."""
    p = proj.copy()
    for c, v in (("base", None), ("role", None), ("mult", 1.0)):
        if c not in p:
            p[c] = p["id"] if c == "base" else v
    if entries is None:
        p["pos"], p["team"], p["game"], p["injury"] = "", "", "", ""
        p["elig"] = [[] for _ in range(len(p))]
        p["site_id"] = p["base"]
        return p
    slots = entries["slots"]
    showdown = is_showdown(slots)
    pool = entries["pool"].copy()
    pool["k"] = pool["name"].map(norm_name)
    pool["prole"] = pool["elig"].map(lambda el: next((slot_role(e) for e in el if slot_role(e)), None)
                                     if el and all(slot_role(e) for e in el) else None)
    info = pool.drop_duplicates("k").set_index("k")
    by_id = pool.drop_duplicates("id").set_index("id")
    rows = []
    for r in p.to_dict("records"):
        d = dict(r)
        d["role"] = d["role"] if isinstance(d.get("role"), str) else None
        src = by_id.loc[d["base"]] if d["base"] in by_id.index else (
            info.loc[norm_name(d["name"].split(" (")[0])] if norm_name(d["name"].split(" (")[0]) in info.index
            else None)
        for c in ("pos", "game", "team", "injury"):
            d[c] = src[c] if src is not None else ""
        if d.get("salary") is None or d["salary"] != d["salary"]:
            d["salary"] = src["salary_site"] if src is not None else np.nan
        # the ID the site expects: DraftKings lists Captain and FLEX under different IDs
        site_id = d["base"]
        if src is not None:
            k = norm_name(src["name"])
            same = pool[(pool["k"] == k) & (pool["prole"].isna() if d["role"] is None
                                            else pool["prole"] == d["role"])]
            site_id = same["id"].iloc[0] if len(same) else src.name if src.name in by_id.index else d["base"]
        d["site_id"] = site_id
        if showdown:
            d["elig"] = [x for x in slots if slot_role(x) == d["role"]]
        else:
            d["elig"] = list(src["elig"]) if src is not None and isinstance(src["elig"], list) else []
        rows.append(d)
    m = pd.DataFrame(rows)
    m["opp"] = [_opp(g, t) for g, t in zip(m["game"], m["team"])]
    return m


def _opp(game, team):
    teams = [x for x in re.split(r"[@\s]+", str(game)) if x]
    return next((x for x in teams[:2] if x != team), "") if team in teams[:2] else ""


def resolve_lineups(uni, players):
    """Map universe IDs onto player rows (DraftKings Captain IDs differ from FLEX IDs)."""
    known = set(players["id"])
    site_to_row = dict(zip(players["site_id"].astype(str), players["id"]))

    def fix(pid):
        if pid in known:
            return pid
        role = pid.split(":", 1)[0] if base_of(pid) != pid else None
        raw = base_of(pid)
        row = site_to_row.get(raw)
        if row is None:
            return pid
        b = base_of(row)
        return f"{role}:{b}" if role else b

    uni = uni.copy()
    uni["ids"] = uni["ids"].map(lambda ids: tuple(fix(i) for i in ids))
    return uni


# ---------------------------------------------------------------- sim results: who shows up
def rank_key(uni, by):
    for k in [by, "p90", "proj"]:
        if k in uni and uni[k].notna().any():
            return k
    return "proj"


def top_lineups(uni, top_pct, by):
    key = rank_key(uni, by)
    n = max(1, round(len(uni) * top_pct / 100))
    return uni.sort_values(key, ascending=False).head(n), key


def exposure(lineups):
    c = Counter(pid for ids in lineups["ids"] for pid in set(ids))
    n = max(len(lineups), 1)
    return {k: v / n * 100 for k, v in c.items()}


def player_report(players, uni, top):
    ue, te = exposure(uni), exposure(top)
    r = players[["id", "name", "pos", "team", "salary", "proj", "own"]].copy()
    r["univ"] = r["id"].map(ue).fillna(0.0)
    r["top"] = r["id"].map(te).fillna(0.0)
    r["lev"] = r["top"] - r["own"].fillna(0)
    return r[(r["univ"] > 0) | (r["proj"] > 0)].sort_values(["top", "proj"], ascending=False).reset_index(drop=True)


def common_combos(top, ids_ok, size, n=10):
    c = Counter()
    for ids in top["ids"]:
        keep = sorted(x for x in set(ids) if x in ids_ok)
        c.update(itertools.combinations(keep, size))
    tot = max(len(top), 1)
    return [(combo, cnt / tot * 100) for combo, cnt in c.most_common(n)]


def suggest_core(report, top, size=2, min_top=20.0):
    """Most common pair (or trio) in the top lineups among players who show up in at least min_top%."""
    ok = set(report.loc[report["top"] >= min_top, "id"])
    combos = common_combos(top, ok, size, n=1)
    if combos:
        return list(combos[0][0])
    return list(report.head(size)["id"])


def contains_all(lineups, core):
    """Core entries: a plain player ID means 'in any spot'; 'MVP:<id>' means 'in the MVP spot'."""
    if not core:
        return np.ones(len(lineups), dtype=bool)

    def ok(ids):
        b = bases(ids)
        return all((c in ids) if base_of(c) != c else (c in b) for c in core)

    return lineups["ids"].map(ok).to_numpy()


def goalie_conflicts(ids, players):
    """Skaters in the lineup who play against the lineup's goalie."""
    pi = players.set_index("id")
    gs = [i for i in ids if i in pi.index and pi.at[i, "pos"] == "G"]
    if not gs:
        return 0
    opp = {pi.at[g, "opp"] for g in gs}
    return sum(1 for i in ids if i in pi.index and pi.at[i, "pos"] != "G" and pi.at[i, "team"] in opp)


# ---------------------------------------------------------------- building lineups (optimizer)
class Builder:
    """Max-projection lineups with locked core players, via an integer program."""

    def __init__(self, players, slots, cap, max_per_team, no_opp_goalie=False):
        self.p = players.reset_index(drop=True)
        self.slots = list(slots)
        self.cap = cap
        self.pairs = [(i, s) for i in range(len(self.p)) for s, name in enumerate(self.slots)
                      if name in self.p.at[i, "elig"]]
        P, S, V = len(self.p), len(self.slots), len(self.pairs)
        self.base_list = sorted(set(self.p["base"]))
        bix = {b: k for k, b in enumerate(self.base_list)}
        A_slot, A_play, A_base = lil_matrix((S, V)), lil_matrix((P, V)), lil_matrix((len(self.base_list), V))
        sal = np.zeros(V)
        teams = sorted(t for t in self.p["team"].unique() if t)
        A_team = lil_matrix((len(teams), V))
        tix = {t: k for k, t in enumerate(teams)}
        for v, (i, s) in enumerate(self.pairs):
            A_slot[s, v] = 1
            A_play[i, v] = 1
            A_base[bix[self.p.at[i, "base"]], v] = 1
            sal[v] = self.p.at[i, "salary"]
            t = self.p.at[i, "team"]
            if t in tix:
                A_team[tix[t], v] = 1
        self.A_slot, self.A_play, self.A_base = A_slot.tocsr(), A_play.tocsr(), A_base.tocsr()
        self.sal, self.A_team, self.max_per_team = sal, A_team.tocsr(), max_per_team
        self.bix = bix
        # NHL: no skaters facing your own goalie  ->  (opposing skaters) + 9 * goalie <= 9
        self.A_goalie = None
        if no_opp_goalie and "pos" in self.p and (self.p["pos"] == "G").any():
            goalies = [i for i in range(P) if self.p.at[i, "pos"] == "G"]
            A = lil_matrix((len(goalies), V))
            for k, g in enumerate(goalies):
                opp = self.p.at[g, "opp"]
                for v, (i, s) in enumerate(self.pairs):
                    if i == g:
                        A[k, v] = S
                    elif opp and self.p.at[i, "team"] == opp and self.p.at[i, "pos"] != "G":
                        A[k, v] = 1
            self.A_goalie = A.tocsr()

    def solve(self, values, lock=(), ban=(), min_salary=0):
        V = len(self.pairs)
        c = -np.array([values[i] for i, _ in self.pairs])
        lo_p, hi_p = np.zeros(len(self.p)), np.ones(len(self.p))
        lo_b, hi_b = np.zeros(len(self.base_list)), np.ones(len(self.base_list))
        idx = {pid: i for i, pid in enumerate(self.p["id"])}
        for pid in lock:          # plain ID = this player in any spot; 'MVP:<id>' = in that spot
            if base_of(pid) == pid and pid in self.bix:
                lo_b[self.bix[pid]] = 1
            elif pid in idx:
                lo_p[idx[pid]] = 1
        for pid in ban:
            if base_of(pid) == pid and pid in self.bix:
                hi_b[self.bix[pid]] = 0
            elif pid in idx:
                hi_p[idx[pid]] = 0
        cons = [LinearConstraint(self.A_slot, 1, 1), LinearConstraint(self.A_play, lo_p, hi_p),
                LinearConstraint(self.A_base, lo_b, hi_b),
                LinearConstraint(self.sal.reshape(1, -1), min_salary, self.cap)]
        if self.A_team.shape[0]:
            cons.append(LinearConstraint(self.A_team, 0, self.max_per_team))
        if self.A_goalie is not None:
            cons.append(LinearConstraint(self.A_goalie, 0, len(self.slots)))
        res = milp(c, constraints=cons, integrality=np.ones(V), bounds=Bounds(0, 1),
                   options={"time_limit": 5})
        if res.x is None:
            return None
        chosen = [self.pairs[v] for v in np.flatnonzero(res.x > 0.5)]
        by_slot = {s: i for i, s in chosen}
        if len(by_slot) != len(self.slots):
            return None
        return tuple(self.p.at[by_slot[s], "id"] for s in range(len(self.slots)))


def max_per_team_for(site, slots):
    return len(slots) - 1 if is_showdown(slots) else MAX_PER_TEAM[site]   # single game: both teams needed


def build_lineups(players, slots, cap, max_per_team, core, ban, n, noise, min_salary, seed=0,
                  no_opp_goalie=False):
    """n lineups around the core: each solve uses projections jittered by `noise` so the builds differ.
    The jitter is per player, so a player's MVP and regular versions move together."""
    usable = players[(players["proj"] > 0) & players["elig"].map(len).gt(0)]
    b = Builder(usable, slots, cap, max_per_team, no_opp_goalie=no_opp_goalie)
    rng = np.random.default_rng(seed)
    base_proj = b.p["proj"].to_numpy()
    bidx = b.p["base"].map(b.bix).to_numpy()
    out, seen = [], set()
    for k in range(n * 2):
        vals = base_proj if k == 0 else base_proj * np.exp(noise * rng.standard_normal(len(b.base_list)))[bidx]
        ids = b.solve(vals, lock=core, ban=ban, min_salary=min_salary)
        if ids is None:
            if k == 0:
                return []                          # the core itself doesn't fit
            continue
        key = frozenset(ids)
        if key not in seen:
            seen.add(key)
            out.append(ids)
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------- the field (opponents)
FIELD_STRENGTH = {"Casual": (1.0, 0.94), "Typical": (0.6, 0.97), "Sharp": (0.3, 0.985)}  # share kept, min salary


def build_field(players, slots, cap, max_per_team, n, min_frac=None, iters=4, seed=1, strength="Typical"):
    """Lineups whose player exposure matches projected ownership. Stronger fields keep only the
    best-projected share of them and spend more of the cap, like real players do."""
    keep, mf = FIELD_STRENGTH.get(strength, FIELD_STRENGTH["Typical"])
    min_frac = mf if min_frac is None else min_frac
    target = n
    n = int(np.ceil(n / keep))
    rng = np.random.default_rng(seed)
    p = players[(players["proj"] > 0) & players["elig"].map(len).gt(0)].reset_index(drop=True)
    P = len(p)
    sal = p["salary"].to_numpy(float)
    teams = p["team"].to_numpy()
    own = p["own"].fillna(0.5).clip(lower=0.2).to_numpy(float).copy()
    roles = p["role"].fillna("").to_numpy() if "role" in p else np.array([""] * P)
    for ro in set(roles):                               # each spot type's ownership adds up to its slots x 100%
        n_sl = sum(1 for x in slots if (slot_role(x) or "") == ro) or len(slots)
        m_ = roles == ro
        own[m_] = own[m_] * (n_sl * 100 / own[m_].sum())
    base_ix = pd.factorize(p["base"] if "base" in p else p["id"])[0]
    elig = [[i for i in range(P) if name in p.at[i, "elig"]] for name in slots]
    order = sorted(range(len(slots)), key=lambda s: len(elig[s]))   # scarcest spot first
    min_sal = sal.min()
    w = own.copy()
    lineups = []
    for it in range(iters):
        lineups = []
        tries = 0
        while len(lineups) < n and tries < n * 60:
            tries += 1
            used, total, tcount, pick = set(), 0.0, Counter(), [None] * len(slots)
            ok = True
            for k, s in enumerate(order):
                left = len(slots) - k - 1
                cand = [i for i in elig[s] if base_ix[i] not in used and total + sal[i] + left * min_sal <= cap
                        and tcount[teams[i]] < max_per_team]
                if not cand:
                    ok = False
                    break
                ww = w[cand]
                i = cand[rng.choice(len(cand), p=ww / ww.sum())]
                pick[s], total = i, total + sal[i]
                used.add(base_ix[i])
                tcount[teams[i]] += 1
            if ok and total >= cap * min_frac:
                lineups.append(pick)
        if not lineups:
            break
        exp = np.bincount(np.array(lineups).ravel(), minlength=P) / len(lineups) * 100
        w = w * np.clip((own + 0.5) / (exp + 0.5), 0.5, 2.0)   # nudge weights toward projected ownership
    ids = p["id"].to_numpy()
    if lineups and keep < 1:
        proj = p["proj"].to_numpy(float)
        lineups = sorted(lineups, key=lambda l: -proj[l].sum())[:target]
    return [tuple(ids[i] for i in l) for l in lineups]


# ---------------------------------------------------------------- contest sim
def simulate_scores(players, sport, n_sims, seed=2, model=None):
    """Correlated fantasy scores: one row per sim, one column per player row.
    Single-game MVP / Captain rows score their multiplier x the same player's outcome.
    NHL goalies go the opposite way of the skaters they face (and of high-scoring games)."""
    m = {**SPORT_MODEL.get(sport, SPORT_MODEL["NBA"]), **(model or {})}
    rng = np.random.default_rng(seed)
    p = players.reset_index(drop=True)
    base = p["base"] if "base" in p else p["id"]
    mult = p["mult"].fillna(1.0).to_numpy(float) if "mult" in p else np.ones(len(p))
    b_codes, b_uni = pd.factorize(base)
    first = pd.Series(range(len(p))).groupby(b_codes).first().to_numpy()   # one row per player
    bp = p.iloc[first].reset_index(drop=True)
    B = len(bp)
    proj = (bp["proj"].clip(lower=0).to_numpy(float) / mult[first])
    teams = bp["team"].replace("", "?").to_numpy()
    games = bp["game"].replace("", "?").to_numpy()
    opps = bp["opp"].replace("", "?").to_numpy() if "opp" in bp else np.array(["?"] * B)
    goalie = (bp["pos"] == "G").to_numpy() if sport == "NHL" and "pos" in bp else np.zeros(B, bool)
    tu = np.unique(np.concatenate([teams, opps]))
    t_ix = {t: k for k, t in enumerate(tu)}
    ti = np.array([t_ix[t] for t in teams])
    oi = np.array([t_ix[t] for t in opps])
    gu, gi = np.unique(games, return_inverse=True)
    a, g = m["team"], m["game"]
    T = rng.standard_normal((n_sims, len(tu)))
    G = rng.standard_normal((n_sims, len(gu)))
    z = np.sqrt(max(1 - a - g, 0.05)) * rng.standard_normal((n_sims, B)) + np.sqrt(a) * T[:, ti] + np.sqrt(g) * G[:, gi]
    if goalie.any():
        c_opp = 0.30          # how strongly the other team's scoring hurts the goalie
        zg = (np.sqrt(max(1 - 0.10 - c_opp - g, 0.05)) * rng.standard_normal((n_sims, B))
              + np.sqrt(0.10) * T[:, ti] - np.sqrt(c_opp) * T[:, oi] - np.sqrt(g) * G[:, gi])
        z[:, goalie] = zg[:, goalie]
    sigma = np.sqrt(np.log(1 + m["cv"] ** 2))
    base_scores = proj * np.exp(sigma * z - sigma ** 2 / 2)
    return base_scores[:, b_codes] * mult


def incidence(lineups, id_index):
    M = np.zeros((len(lineups), len(id_index)), dtype=np.float32)
    for r, ids in enumerate(lineups):
        for pid in ids:
            j = id_index.get(pid)
            if j is not None:
                M[r, j] = 1
    return M


def parse_payouts(text):
    """'1st $40.00 / 5th - 6th $7.50 / 30-55: 1.5' lines -> list of prizes by finishing place (index 0 = 1st)."""
    prizes = {}
    for line in str(text).splitlines():
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?", line)
        if len(nums) < 2:
            continue
        vals = [float(x.replace(",", "")) for x in nums]
        lo, hi, amt = (vals[0], vals[1], vals[-1]) if len(vals) >= 3 else (vals[0], vals[0], vals[-1])
        for place in range(int(lo), int(hi) + 1):
            prizes[place] = amt
    if not prizes:
        return []
    out = [0.0] * max(prizes)
    for place, amt in prizes.items():
        out[place - 1] = amt
    return out


def contest_sim(candidates, field, players, sport, field_size, n_sims=2000, my_entries=1, payouts=None,
                seed=3, model=None):
    """Each candidate vs the other entries in the contest (opponents drawn from the field pool), n_sims times.
    Returns a table per candidate plus the raw sim arrays needed to pick a set of entries."""
    id_index = {pid: j for j, pid in enumerate(players["id"])}
    scores = simulate_scores(players, sport, n_sims, seed=seed, model=model).astype(np.float32)
    cand = scores @ incidence(candidates, id_index).T          # sims x candidates
    fld = scores @ incidence(field, id_index).T                # sims x field pool
    rng = np.random.default_rng(seed + 1)
    k = max(field_size - max(my_entries, 1), 1)                # opponents (your other entries are added later)
    opp = np.take_along_axis(fld, rng.integers(0, fld.shape[1], size=(n_sims, k)), axis=1)
    opp.sort(axis=1)
    above = np.empty(cand.shape, dtype=np.int32)
    for s_ in range(n_sims):
        above[s_] = k - np.searchsorted(opp[s_], cand[s_], side="right")   # opponents who beat this lineup
    rank = above + 1
    pay = payout_table(payouts, field_size)
    places = int((pay > 0).sum()) if payouts else max(1, int(round(field_size * 0.2)))
    out = pd.DataFrame({"win": (rank == 1).mean(0) * 100, "cash": (rank <= places).mean(0) * 100,
                        "mean": cand.mean(0), "p90": np.percentile(cand, 90, 0)})
    out["ev"] = pay[np.minimum(rank, len(pay) - 1)].mean(0) if payouts else np.nan
    return out, {"cand": cand, "above": above, "pay": pay}


def payout_table(payouts, field_size):
    """Prize by rank (index = rank), padded with zeros; index 0 unused."""
    pay = np.zeros(field_size + 2)
    for i, amt in enumerate(payouts or []):
        if i + 1 < len(pay):
            pay[i + 1] = amt
    return pay


def pick_set(lineups, sim, n, max_shared, ev_order):
    """Choose n lineups that together win the most money: each pick accounts for your other entries
    (they can't both finish 1st, and they push each other down the standings)."""
    cand, above, pay = sim["cand"], sim["above"], sim["pay"]
    top = len(pay) - 1
    chosen = []
    sets = [bases(l) for l in lineups]
    for _ in range(min(n, len(lineups))):
        beat_c = np.zeros(cand.shape, dtype=np.int32)          # chosen entries that beat each candidate
        for t in chosen:
            beat_c += cand[:, [t]] > cand
        total = pay[np.minimum(1 + above + beat_c, top)].astype(np.float64)
        for t in chosen:                                         # candidate pushes chosen entries down
            others = sum((cand[:, u] > cand[:, t]).astype(np.int32) for u in chosen if u != t) \
                if len(chosen) > 1 else 0
            rt = 1 + above[:, t] + others
            total += pay[np.minimum(rt[:, None] + (cand > cand[:, [t]]), top)]
        score = total.mean(0)
        ok = np.array([i not in chosen and all(len(sets[i] & sets[t]) <= max_shared for t in chosen)
                       for i in range(len(lineups))])
        if not ok.any():
            break
        score[~ok] = -np.inf
        chosen.append(int(np.argmax(score)))
    return chosen, (float(score[chosen[-1]]) if chosen else 0.0)


# ---------------------------------------------------------------- picking + filling the entries file
def pick_for_entries(ranked, entries, max_shared):
    """One lineup per entry: best first; within a contest, picks share at most max_shared players."""
    picks = {}
    for cid, grp in entries.groupby("contest_id", sort=False):
        chosen = []
        for ids in ranked:
            if len(chosen) >= len(grp):
                break
            s = bases(ids)
            if all(len(s & bases(c)) <= max_shared for c in chosen):
                chosen.append(ids)
        for eid, ids in zip(grp["entry_id"], chosen):
            picks[eid] = ids
    return picks


def fill_entries(entries_obj, picks, players):
    """Upload file: the site's own columns, with each entry's slots filled in roster order."""
    site, slots = entries_obj["site"], entries_obj["slots"]
    pid_to_site = dict(zip(players["id"], players["site_id"]))
    n_fixed = 4
    header = entries_obj["header"][: n_fixed + len(slots)]
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(header)
    for r in entries_obj["rows"][1:]:
        if not r or not r[0].strip() or (site == "DraftKings" and not r[0].strip()[0].isdigit()):
            continue
        eid = r[0].strip()
        row = list(r[:n_fixed])
        ids = picks.get(eid)
        if ids:
            row += [pid_to_site[i] for i in ids]          # both sites accept the player ID on its own
        else:
            row += (list(r[n_fixed:n_fixed + len(slots)]) + [""] * len(slots))[:len(slots)]
        w.writerow(row)
    return out.getvalue()


def order_for_slots(ids, players, slots):
    """Put a lineup's players into the site's slot order (needed for universe lineups from another order)."""
    el = dict(zip(players["id"], players["elig"]))
    ids = list(ids)
    # try the given order first
    if all(slots[k] in el.get(ids[k], []) for k in range(len(slots))):
        return tuple(ids)
    # otherwise assign by matching, scarcest slot first
    order = sorted(range(len(slots)), key=lambda s: sum(slots[s] in el.get(i, []) for i in ids))
    res, used = [None] * len(slots), set()

    def place(k):
        if k == len(order):
            return True
        s = order[k]
        for i in ids:
            if i not in used and slots[s] in el.get(i, []):
                used.add(i)
                res[s] = i
                if place(k + 1):
                    return True
                used.discard(i)
        return False

    return tuple(res) if place(0) else None
