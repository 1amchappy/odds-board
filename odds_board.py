"""Odds Board: fair odds, best price and EV for every game in a sport."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from common import (DEMO, GAME_MARKETS, MIN_OTHER_BOOKS, ONE_SIDED_VIG, BOOK_NAMES, SPORTS, book_name,
                    bump_nonce, event_time, fetch_lines, fetch_props, fmt_odds, nonce, short_team,
                    to_american, to_decimal, to_prob)


def analyze(events, my_books):
    """Every bet at every book, with leave-one-out fair probability and EV. Keeps the best price per bet."""
    rows = []
    for ev in events:
        home = ev["home_team"]
        for b in ev.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m["outcomes"]:
                    player = o.get("description", "") or ""
                    if "D/ST" in player or "Defense" in player:
                        continue
                    point = o.get("point")
                    pair_pt = (point if o["name"] == home else -point) if m["key"] == "spreads" else point
                    rows.append({"event_id": ev["id"], "book": b["key"], "market": m["key"], "player": player,
                                 "side": o["name"], "point": point, "price": o["price"],
                                 "pair": (ev["id"], m["key"], player, pair_pt),
                                 "sel": (ev["id"], m["key"], player, o["name"], point)})
    odds = pd.DataFrame(rows)
    if odds.empty:
        return odds
    odds["imp"] = odds["price"].map(to_prob)
    g = odds.groupby(["book", "pair"])["imp"]
    odds["n_sides"] = g.transform("size")
    odds["fair"] = np.where(odds["n_sides"] >= 2, odds["imp"] / g.transform("sum"),
                            odds["imp"] / (1 + ONE_SIDED_VIG))
    out = []
    for _, d in odds.groupby("sel", sort=False):
        mine = d if not my_books else d[d["book"].isin(my_books)]
        for _, r in mine.iterrows():
            others = d[d["book"] != r["book"]]
            if len(others) < MIN_OTHER_BOOKS:
                continue
            p = others["fair"].median()
            out.append({**r.to_dict(), "fair_prob": p, "ev": p * to_decimal(r["price"]) - 1,
                        "n_books": len(d), "est": bool((d["n_sides"] < 2).all())})
    board = pd.DataFrame(out)
    if board.empty:
        return board
    return board.sort_values("ev", ascending=False).drop_duplicates("sel").reset_index(drop=True)


def bet_label(r):
    m, side, pt = r["market"], r["side"], r["point"]
    if m == "h2h":
        return f"{short_team(side)} ML"
    if m == "spreads":
        return f"{short_team(side)} {pt:+g}"
    if m == "totals":
        return f"{side} {pt:g}"
    stat = m
    for pre in ("player_", "batter_", "pitcher_"):
        stat = stat.replace(pre, "")
    stat = stat.replace("_", " ")
    return f"{r['player']} {stat}" + ("" if side == "Yes" else f" {side} {pt:g}")


def to_table(df, min_ev):
    return pd.DataFrame({
        "": np.where(df["ev"] >= min_ev, "🟢", ""),
        "Bet": df.apply(bet_label, axis=1),
        "Book": df["book"].map(book_name),
        "Price": df["price"].map(fmt_odds),
        "Fair": df["fair_prob"].map(lambda p: fmt_odds(to_american(p))),
        "EV %": (df["ev"] * 100).round(1),
    })


TABLE_CONFIG = {"EV %": st.column_config.NumberColumn(format="%.1f%%"), "": st.column_config.TextColumn(width=30)}

# ---------------------------------------------------------------- page
st.title("🎯 Odds Board")
if DEMO:
    st.info("Demo mode: these are made-up odds. Add ODDS_API_KEY in your app's secrets to go live.")
st.session_state.setdefault("props_open", set())

with st.expander("⚙️ Settings", expanded=False):
    sport = st.selectbox("Sport", list(SPORTS), key="ob_sport")
    tz_name = st.selectbox("Time zone", ["America/Chicago", "America/New_York", "America/Denver",
                                         "America/Los_Angeles"], key="ob_tz")
    window = st.selectbox("Show games starting within", ["24 hours", "3 days", "7 days", "All"], index=2,
                          key="ob_window")
    min_ev = st.slider("Highlight bets with EV of at least", 0.0, 10.0, 2.0, 0.5, format="%.1f%%",
                       key="ob_min_ev") / 100
    my_book_names = st.multiselect("My books (blank = all books)", sorted(set(BOOK_NAMES.values())),
                                   key="ob_my_books")
tz = ZoneInfo(tz_name)
name_to_keys = {}
for k, v in BOOK_NAMES.items():
    name_to_keys.setdefault(v, []).append(k)
my_books = [k for n in my_book_names for k in name_to_keys[n]]

sport_key, prop_markets = SPORTS[sport]
n = nonce(sport)

c1, c2 = st.columns([3, 1])
with c2:
    if st.button("🔄 Refresh", width="stretch", key="ob_refresh"):
        bump_nonce(sport)
        st.rerun()

try:
    with st.spinner("Getting odds..."):
        events, remaining, fetched = fetch_lines(sport_key, n)
except Exception as e:
    st.error(str(e))
    st.stop()

now = datetime.now(timezone.utc)
limit = {"24 hours": 1, "3 days": 3, "7 days": 7}.get(window)
if limit:
    events = [e for e in events if event_time(e) <= now + timedelta(days=limit)]

with c1:
    age = int((now - fetched).total_seconds() // 60)
    st.caption(f"**{sport}** · {len(events)} games · updated {fetched.astimezone(tz):%-I:%M %p}"
               f" ({age} min ago)" + (f" · {remaining} credits left" if remaining else ""))

if not events:
    st.warning("No games found in this window. Try a longer window in Settings.")
    st.stop()

board = analyze(events, my_books)
if board.empty:
    st.warning("Not enough books posting the same numbers yet.")
    st.stop()

st.subheader("Best bets right now")
hot = board[board["ev"] >= min_ev]
if hot.empty:
    st.caption(f"No game lines at +{min_ev:.1%} EV or better. That's normal: spreads and totals are efficient. "
               "Check props inside a game.")
else:
    matchup = {e["id"]: f"{short_team(e['away_team'])} @ {short_team(e['home_team'])}" for e in events}
    t = to_table(hot, min_ev).drop(columns="")
    t.insert(0, "Game", hot["event_id"].map(matchup).values)
    st.dataframe(t, hide_index=True, width="stretch", column_config=TABLE_CONFIG)

st.subheader("Games")
for ev in sorted(events, key=lambda e: e["commence_time"]):
    start = event_time(ev)
    when = "🔴 LIVE" if start <= now else f"{start.astimezone(tz):%a %-I:%M %p}"
    gb = board[board["event_id"] == ev["id"]]
    spread_home = gb[(gb["market"] == "spreads") & (gb["side"] == ev["home_team"])]["point"]
    total = gb[gb["market"] == "totals"]["point"]
    bits = [f"{short_team(ev['away_team'])} @ {short_team(ev['home_team'])}", when]
    if len(spread_home):
        sp = spread_home.mode().iloc[0]
        bits.append(f"{short_team(ev['home_team'])} {sp:+g}" if sp < 0 else f"{short_team(ev['away_team'])} {-sp:+g}")
    if len(total):
        bits.append(f"O/U {total.mode().iloc[0]:g}")
    n_hot = int((gb["ev"] >= min_ev).sum())
    if n_hot:
        bits.append(f"🟢 {n_hot}")

    with st.expander(" · ".join(bits)):
        if gb.empty:
            st.caption("Not enough books to compare yet.")
        else:
            order = {"spreads": 0, "totals": 1, "h2h": 2}
            gb = gb.assign(o=gb["market"].map(order)).sort_values(["o", "point", "side"])
            st.dataframe(to_table(gb, min_ev), hide_index=True, width="stretch", column_config=TABLE_CONFIG)

        if ev["id"] not in st.session_state.props_open:
            if st.button(f"Load props (~{len(prop_markets)} credits)", key=f"props_{ev['id']}"):
                st.session_state.props_open.add(ev["id"])
                st.rerun()
        else:
            try:
                with st.spinner("Getting props..."):
                    pev, _, _ = fetch_props(sport_key, ev["id"], tuple(prop_markets), n)
                pb = analyze([pev], my_books)
                pb = pb[~pb["market"].isin(GAME_MARKETS)] if not pb.empty else pb
            except Exception as e:
                st.error(str(e))
                pb = pd.DataFrame()
            if pb.empty:
                st.caption("No props posted yet (or not enough books on the same lines).")
            else:
                show_all = st.toggle("Show all props", key=f"all_{ev['id']}")
                view = pb if show_all else pb[pb["ev"] >= min_ev]
                if view.empty:
                    st.caption(f"No props at +{min_ev:.1%} EV or better. Toggle 'Show all props' to see every line.")
                else:
                    t = to_table(view, min_ev)
                    if view["est"].any():
                        t["Note"] = np.where(view["est"], "vig est.", "")
                    st.dataframe(t, hide_index=True, width="stretch", column_config=TABLE_CONFIG)

with st.expander("ℹ️ How to read this"):
    st.markdown(
        "- **Fair** is what the bet should cost with the vig removed, based on the other books.\n"
        "- **EV %** is expected profit per $1 at that price. +5% ≈ 5¢ per $1 over the long run.\n"
        "- Most game lines show slightly negative EV. That's normal; value usually shows up in props "
        "or at one book that's slow to move.\n"
        "- EV above ~10% usually means news (injury, lineup, weather) the price hasn't caught up to. Check first.\n"
        "- Game lines are saved for 10 minutes and props for 3 hours, so reopening the app doesn't spend credits. "
        "Tap Refresh for fresh prices."
    )
