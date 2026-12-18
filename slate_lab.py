"""Slate Lab: read Sim Savant's sims, find the core, build around it, and sim small fields."""
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

import slate_engine as E

st.title("🧪 Slate Lab")
st.caption("Sim Savant exports → who shows up in winning lineups → your core → lineups built and simmed "
           "against a small field.")

# ---------------------------------------------------------------- files
store = st.session_state.setdefault("lab_files", {})   # kind -> (file name, bytes); survives page switches
KIND_LABEL = {"projections": "Projections & ownership", "lineups": "Lineups (universe / selected)",
              "fd_entries": "FanDuel entries file", "dk_entries": "DraftKings entries file"}

with st.expander("📂 Files" + (f" · {len(store)} loaded" if store else ""), expanded=not store):
    st.markdown("Add from your Downloads: **Sim-Savant-Projections…csv**, the **universe** export "
                "(the big lineups file), and your **FanDuel entries upload template** or **DKEntries** file.")
    ups = st.file_uploader("Drop files", type="csv", accept_multiple_files=True, label_visibility="collapsed",
                           key=f"lab_up_{st.session_state.get('lab_up_n', 0)}")
    for f in ups or []:
        data = f.getvalue()
        kind = E.detect_kind(E.read_rows(data))
        if kind == "lineups":   # universe vs selected: keep the bigger one as the universe
            kind = "universe" if len(data) >= len(store.get("universe", ("", b""))[1]) else "selected"
            if kind == "universe" and "universe" in store and store["universe"][0] != f.name:
                store["selected"] = store["universe"]
        if kind:
            store[kind] = (f.name, data)
        else:
            st.warning(f"Didn't recognize {f.name}.")
    for k, (name, data) in store.items():
        st.markdown(f"✅ **{KIND_LABEL.get(k, k.title())}** · {name}")
    if store and st.button("Clear files"):
        st.session_state.lab_files = {}
        st.session_state.lab_up_n = st.session_state.get("lab_up_n", 0) + 1
        st.session_state.pop("lab_results", None)
        st.session_state.pop("lab_by_contest", None)
        st.rerun()

if "projections" not in store:
    st.info("Start with the Sim Savant projections file. Add the universe to see who shows up in the top "
            "lineups, and the entries file to build, sim and fill your contests.")
    st.stop()


def digest(*parts):
    h = hashlib.md5()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()


@st.cache_data(show_spinner=False, max_entries=8)
def load_all(proj_bytes, entries_bytes, entries_kind, uni_bytes):
    proj = E.load_projections(E.read_rows(proj_bytes))
    ent = None
    if entries_bytes:
        rows = E.read_rows(entries_bytes)
        ent = E.load_fd_entries(rows) if entries_kind == "fd_entries" else E.load_dk_entries(rows)
    players = E.build_players(proj, ent)
    uni = None
    if uni_bytes:
        _, uni = E.load_lineups(E.read_rows(uni_bytes))
        uni = E.resolve_lineups(uni, players)
    return proj, ent, players, uni


ent_kind = "fd_entries" if "fd_entries" in store else "dk_entries" if "dk_entries" in store else None
try:
    proj, ent, players, uni = load_all(store["projections"][1], store[ent_kind][1] if ent_kind else None, ent_kind,
                                       store["universe"][1] if "universe" in store else None)
except ValueError as e:
    st.error(str(e))
    st.stop()

name_of = dict(zip(players["id"], players["name"]))
site = ent["site"] if ent else ("FanDuel" if "-" in str(players["id"].iloc[0]) else "DraftKings")
sport = E.infer_sport(ent["slots"], ent["pool"]) if ent else None
showdown = E.is_showdown(ent["slots"]) if ent else players["role"].notna().any()
label_of = {r.id: f"{r.name}{' (any spot' if showdown and E.base_of(r.id) == r.id else ' ('}"
                  f"{', ' if showdown and E.base_of(r.id) == r.id else ''}{r.pos or '?'}, ${(r.salary or 0) / 1000:.1f}K)"
            for r in players.itertuples()}
if showdown:
    st.caption(f"Single-game slate · {site} · the bonus spot scores "
               f"{players['mult'].max():.1f}x" + (f" · {sport}" if sport else ""))

tab_sims, tab_core, tab_build, tab_entries = st.tabs(["1 · Sim results", "2 · Core", "3 · Build & sim", "4 · Entries"])

# ---------------------------------------------------------------- 1. sim results
with tab_sims:
    if uni is None or uni.empty:
        st.info("Add Sim Savant's universe export (the big lineups CSV) to see who shows up in the top lineups.")
        report, top = None, None
    else:
        metrics = {"P90 (ceiling)": "p90", "Projection": "proj", "Top 1%": "top1", "ROI": "roi", "Savant Score": "savant"}
        metrics = {k: v for k, v in metrics.items() if v in uni and uni[v].notna().any()}
        c1, c2 = st.columns(2)
        by_label = c1.selectbox("Rank lineups by", list(metrics), key="lab_by")
        top_pct = c2.slider("Top lineups = top", 2, 25, 10, format="%d%%", key="lab_top")
        top, key = E.top_lineups(uni, top_pct, metrics[by_label])
        report = E.player_report(players, uni, top)
        st.caption(f"{len(uni):,} lineups in the universe · top {top_pct}% = {len(top):,} lineups by {by_label}")

        tbl = report.assign(salary=report["salary"] / 1000).rename(columns={
            "name": "Player", "pos": "Pos", "team": "Team", "salary": "Sal", "proj": "Proj", "own": "Own",
            "top": "Top", "univ": "Univ", "lev": "Top − Own"})
        st.dataframe(tbl[["Player", "Pos", "Team", "Sal", "Proj", "Own", "Top", "Univ", "Top − Own"]].head(60),
                     hide_index=True, width="stretch", height=560, column_config={
                         "Sal": st.column_config.NumberColumn(format="$%.1fK"),
                         "Proj": st.column_config.NumberColumn(format="%.1f"),
                         "Own": st.column_config.NumberColumn(format="%.0f%%"),
                         "Top": st.column_config.ProgressColumn("In top", format="%.0f%%", min_value=0, max_value=100),
                         "Univ": st.column_config.NumberColumn("In universe", format="%.0f%%"),
                         "Top − Own": st.column_config.NumberColumn(format="%+.0f"),
                     })
        st.caption("**In top** = share of the top lineups that use him. **Top − Own** above 0 means the sims like "
                   "him more than the field will play him.")

        ok = set(report.loc[report["top"] >= 15, "id"])
        c1, c2 = st.columns(2)
        for col, size, title in [(c1, 2, "Most common pairs"), (c2, 3, "Most common trios")]:
            combos = E.common_combos(top, ok, size, n=8)
            col.markdown(f"**{title}** in top lineups")
            col.dataframe(pd.DataFrame({"Players": [" + ".join(name_of.get(i, i) for i in c) for c, _ in combos],
                                        "Top": [round(v) for _, v in combos]}),
                          hide_index=True, width="stretch",
                          column_config={"Top": st.column_config.NumberColumn(format="%d%%")})

# ---------------------------------------------------------------- 2. core
with tab_core:
    st.markdown("Your **core** goes in every lineup. Start from what the top lineups agree on, then adjust.")
    size = st.segmented_control("Suggest a", ["Pair", "Trio"], default="Pair", key="lab_core_size")
    if report is not None:
        sugg = E.suggest_core(report, top, size=3 if size == "Trio" else 2)
        if st.button("Use suggested core: " + " + ".join(name_of.get(i, i) for i in sugg)):
            st.session_state.lab_core = sugg
            st.rerun()
    options = list(players.loc[players["proj"] > 0].sort_values("proj", ascending=False)["id"])
    for k_ in ("lab_core", "lab_fade"):            # drop picks from an earlier slate
        if k_ in st.session_state:
            st.session_state[k_] = [x for x in st.session_state[k_] if x in options]
    if showdown:
        st.caption("Pick **a player (any spot)** to lock him in anywhere, or **his MVP / Captain version** to lock him "
                   "in that spot.")
    core = st.multiselect("Core (locked in every lineup)", options, format_func=lambda i: label_of.get(i, i),
                          key="lab_core", max_selections=5)
    fade = st.multiselect("Fade (never used)", options,
                          format_func=lambda i: label_of.get(i, i), key="lab_fade")
    if core:
        sal = players.set_index("id").loc[core, "salary"].sum()
        own = players.set_index("id").loc[core, "own"].fillna(0)
        both = np.prod(own / 100) * 100
        lines = [f"Core salary **${sal:,.0f}** · projected ownership {', '.join(f'{o:.0f}%' for o in own)} "
                 f"(the field plays all together roughly {both:.1f}% of the time if independent)"]
        if uni is not None and report is not None:
            in_u = E.contains_all(uni, core).mean() * 100
            in_t = E.contains_all(top, core).mean() * 100
            lines.append(f"In **{in_t:.0f}%** of the top lineups and {in_u:.0f}% of the universe "
                         f"({'the sims back it' if in_t > in_u * 1.2 else 'no stronger in the top lineups than overall'})")
        st.markdown("\n\n".join(lines))

# ---------------------------------------------------------------- 3. build & sim
with tab_build:
    if ent is None:
        st.info("Add your FanDuel entries upload template or DKEntries file. It has each player's positions, team "
                "and game, which the builder and the sim need.")
    else:
        contests = ent["entries"].groupby(["contest_id", "contest_name"], sort=False).agg(
            n=("entry_id", "size"), fee=("entry_fee", "first")).reset_index()
        c_label = {r.contest_id: f"{r.contest_name} · your entries: {r.n}" for r in contests.itertuples()}
        if st.session_state.get("lab_contest") not in c_label:
            st.session_state.pop("lab_contest", None)
        cid = st.selectbox("Contest", list(c_label), key="lab_contest", format_func=lambda c: c_label[c])
        crow = contests.set_index("contest_id").loc[cid]
        st.caption("Each contest keeps its own settings and results. Run Build & sim once per contest; the Entries "
                   "tab fills every contest from its own run.")
        c1, c2, c3 = st.columns(3)
        field_size = c1.number_input("Entries in contest", 2, 500000, 100, key=f"lab_field_{cid}",
                                     help="The contest's total size (e.g. 237 for 187/237).")
        my_n = c2.number_input("Your entries", 1, 150, int(crow["n"]), key=f"lab_myn_{cid}")
        fee = c3.number_input("Entry fee ($)", 0.0, 10000.0, float(E.num(crow["fee"]) or 0.0), 0.25,
                              key=f"lab_fee_{cid}")
        pay_text = st.text_area("Payouts (paste the prize list from the contest page, one line per place or range)",
                                "", height=150, key=f"lab_payouts_{cid}",
                                placeholder="1st $40.00\n2nd $20.00\n5th - 6th $7.50\n30th - 55th $1.50")
        payouts = E.parse_payouts(pay_text)
        if payouts:
            st.caption(f"Pays {len(payouts)} places · 1st ${payouts[0]:,.2f} · total ${sum(payouts):,.2f}"
                       + (f" · min cash ${payouts[-1]:,.2f}" if len(payouts) > 1 else "")
                       + (f" · rake {1 - sum(payouts) / (field_size * fee):.0%}" if fee else ""))
        else:
            st.caption("No payouts entered: lineups are ranked by win % instead of expected winnings.")
        c1, c2 = st.columns(2)
        strength = c1.select_slider("Field strength", ["Casual", "Typical", "Sharp"], "Typical", key="lab_strength",
                                    help="Sharper fields build higher-projected lineups. Most small-stakes fields "
                                         "with experienced players are Typical to Sharp.")
        n_build = c2.number_input("Lineups to build", 10, 300, 80, step=10, key="lab_nbuild",
                                  help="About 6 per second.")
        n_slots = len(ent["slots"])
        shared = st.slider("Most players two of your lineups can share", 1, n_slots - 1,
                           n_slots - 1 if showdown else max(1, n_slots - 3),
                           key=f"lab_shared_{'sd' if showdown else 'main'}", help="Only matters with more than one entry in a contest.") \
            if my_n > 1 else n_slots
        no_opp_goalie = st.toggle("No skaters against my goalie", value=True, key="lab_goalie_rule",
                                  help="Skips lineups with skaters playing against your goalie.") \
            if sport == "NHL" else False
        use_uni = st.toggle("Also test Sim Savant's lineups that contain the core", value=uni is not None,
                            disabled=uni is None, key="lab_use_uni")
        with st.expander("Advanced"):
            noise = st.slider("Build variety (projection randomness)", 0.0, 0.5, 0.2, 0.05, key="lab_noise")
            cap = E.CAPS.get((site, sport), 60000 if site == "FanDuel" else 50000)
            min_sal = st.slider("Minimum salary", int(cap * 0.8), cap, int(cap * (0.9 if showdown else 0.97)), 100,
                                key=f"lab_minsal_{'sd' if showdown else 'main'}")
            n_sims = st.select_slider("Sims", [500, 1000, 2000, 5000], 2000, key="lab_sims")
            m = E.SPORT_MODEL[sport]
            cv = st.slider("Outcome spread (higher = more boom/bust)", 0.1, 1.2, m["cv"], 0.02, key="lab_cv")
            corr_t = st.slider("Teammates move together", 0.0, 0.5, m["team"], 0.01, key="lab_ct")
            corr_g = st.slider("Same game moves together", 0.0, 0.5, m["game"], 0.01, key="lab_cg")
        st.caption(f"{site} {sport} · ${cap:,} cap · core: "
                   + (" + ".join(name_of.get(i, i) for i in core) if core else "none (set one in Core)"))

        if st.button("🧪 Build & sim", type="primary", width="stretch"):
            slots = ent["slots"]
            fade = [f for f in fade if f not in core]
            mpt = E.max_per_team_for(site, slots)
            with st.status("Working...", expanded=True) as status:
                st.write(f"Building {n_build} lineups around the core...")
                built = E.build_lineups(players, slots, cap, mpt, core, fade, int(n_build), noise, min_sal,
                                        no_opp_goalie=no_opp_goalie)
                if not built:
                    status.update(label="That core doesn't fit under the cap with these settings.", state="error")
                    st.stop()
                cands = {frozenset(l): (l, "Built") for l in built}
                if use_uni and uni is not None:
                    fade_hit = uni["ids"].map(lambda ids: any((f in ids) if E.base_of(f) != f else
                                                              (f in E.bases(ids)) for f in fade)).to_numpy()
                    mask = E.contains_all(uni, core) & ~fade_hit
                    if no_opp_goalie:
                        mask &= uni["ids"].map(lambda ids: E.goalie_conflicts(ids, players) == 0).to_numpy()
                    pool = uni[mask].sort_values(E.rank_key(uni, "p90"), ascending=False).head(150)
                    for ids in pool["ids"]:
                        ordered = E.order_for_slots(ids, players, slots)
                        if ordered and frozenset(ordered) not in cands:
                            cands[frozenset(ordered)] = (ordered, "Sim Savant")
                    st.write(f"Added {len(pool)} Sim Savant lineups with the core.")
                st.write(f"Building a {strength.lower()} field from projected ownership...")
                field = E.build_field(players, slots, cap, mpt, 400, strength=strength)
                st.write(f"Simming {len(cands)} lineups in a {field_size}-entry contest, {n_sims:,} times...")
                lineups = [v[0] for v in cands.values()]
                res, sim = E.contest_sim(lineups, field, players, sport, int(field_size), int(n_sims),
                                         my_entries=int(my_n), payouts=payouts,
                                         model={"cv": cv, "team": corr_t, "game": corr_g})
                res["ids"] = lineups
                res["source"] = [v[1] for v in cands.values()]
                pi = players.set_index("id")
                res["salary"] = [pi.loc[list(l), "salary"].sum() for l in lineups]
                res["proj"] = [pi.loc[list(l), "proj"].sum() for l in lineups]
                res["own"] = [pi.loc[list(l), "own"].fillna(0).sum() for l in lineups]
                chosen, set_ev = [], None
                if my_n > 1:
                    st.write(f"Picking your best set of {min(my_n, 20)}...")
                    order = res["ev"].fillna(res["win"]).to_numpy()
                    sim_for_set = sim if payouts else {**sim, "pay": E.payout_table([1.0], int(field_size))}
                    chosen, set_ev = E.pick_set(lineups, sim_for_set, int(min(my_n, 20)), shared, order)
                res["in_set"] = False
                res.loc[chosen, "in_set"] = True
                res["set_order"] = np.nan
                for k_, c_ in enumerate(chosen):
                    res.loc[c_, "set_order"] = k_
                rank_cols = ["ev", "win"] if payouts else ["win", "cash"]
                res = res.sort_values(rank_cols, ascending=False).reset_index(drop=True)
                st.session_state.setdefault("lab_by_contest", {})[cid] = {
                    "res": res, "field_size": int(field_size), "slots": slots, "payouts": payouts, "fee": float(fee),
                    "my_n": int(my_n), "set_ev": set_ev, "places": len(payouts) if payouts else None,
                    "contest": crow["contest_name"]}
                st.session_state.lab_results = st.session_state.lab_by_contest[cid]
                status.update(label=f"Done: {len(res)} lineups simmed", state="complete", expanded=False)

        R = st.session_state.get("lab_by_contest", {}).get(cid)
        if R:
            res, fee_, has_pay = R["res"], R["fee"], bool(R["payouts"])
            cash_label = f"Cash (top {R['places']})" if has_pay else "Top 20%"
            pi = players.set_index("id")

            def lineup_table(ids):
                return pd.DataFrame({"Slot": R["slots"], "Player": [pi.at[i, "name"] for i in ids],
                                     "Team": [pi.at[i, "team"] for i in ids], "Sal": [pi.at[i, "salary"] for i in ids],
                                     "Proj": [pi.at[i, "proj"] for i in ids], "Own": [pi.at[i, "own"] for i in ids]})

            tcfg = {"Sal": st.column_config.NumberColumn(format="$%d"),
                    "Proj": st.column_config.NumberColumn(format="%.1f"),
                    "Own": st.column_config.NumberColumn(format="%.0f%%")}

            def summary(r):
                bits = []
                if has_pay:
                    bits.append(f"avg **${r['ev']:.2f}** back per ${fee_:g} entry"
                                + (f" (**{r['ev'] / fee_ - 1:+.0%} ROI**)" if fee_ else ""))
                bits += [f"wins {r['win']:.1f}%", f"{cash_label.lower()} {r['cash']:.0f}%",
                         f"proj {r['proj']:.1f}", f"own {r['own']:.0f}%", f"${r['salary']:,.0f}", r["source"]]
                return " · ".join(bits)

            if R["my_n"] > 1 and res["in_set"].any():
                picks = res[res["in_set"]].sort_values("set_order")
                st.subheader(f"Your best {len(picks)} entries")
                if R["my_n"] > len(picks):
                    st.caption(f"The top {len(picks)} are picked as a set. Your other {R['my_n'] - len(picks)} entries "
                               "are filled from the next best lineups on the Entries tab.")
                if R["set_ev"] is not None and has_pay:
                    cost = fee_ * len(picks)
                    st.markdown(f"Together they average **${R['set_ev']:.2f}** back on ${cost:g}"
                                + (f" (**{R['set_ev'] / cost - 1:+.0%} ROI**)" if cost else "")
                                + ". Picked as a set, so they don't all need the same players to hit.")
                for k_, (_, r) in enumerate(picks.iterrows(), 1):
                    with st.expander(f"Entry {k_}: " + ", ".join(name_of[i] for i in r["ids"] if i not in set(core))
                                     [:90], expanded=k_ == 1):
                        st.markdown(summary(r))
                        st.dataframe(lineup_table(r["ids"]), hide_index=True, width="stretch", column_config=tcfg)
                ex = pd.Series([i for ids in picks["ids"] for i in ids]).value_counts() / len(picks) * 100
                st.caption("Exposure: " + ", ".join(f"{name_of[i]} {v:.0f}%" for i, v in ex.items()))
            else:
                best = res.iloc[0]
                st.subheader("Best lineup")
                st.markdown(summary(best) + f" · a random entry wins {100 / R['field_size']:.1f}%")
                st.dataframe(lineup_table(best["ids"]), hide_index=True, width="stretch", column_config=tcfg)

            st.subheader("All lineups")
            st.caption("Win % and ROI assume the field strength you picked. Use them to rank lineups, not as exact odds.")
            core_set = set(core)
            show = pd.DataFrame({"Pick": np.where(res["in_set"], "✅", "")})
            if has_pay:
                show["ROI"] = (res["ev"] / fee_ - 1) * 100 if fee_ else np.nan
                show["Avg $"] = res["ev"]
            show["Win"] = res["win"]
            show[cash_label] = res["cash"]
            show["Proj"], show["Own"], show["Sal"], show["From"] = res["proj"], res["own"], res["salary"], res["source"]
            show["Players (besides core)"] = res["ids"].map(lambda ids: ", ".join(name_of[i] for i in ids
                                                                                    if i not in core_set))
            if not res["in_set"].any():
                show = show.drop(columns="Pick")
            st.dataframe(show.head(100), hide_index=True, width="stretch", height=420, column_config={
                "ROI": st.column_config.NumberColumn(format="%+.0f%%"),
                "Avg $": st.column_config.NumberColumn(format="$%.2f"),
                "Win": st.column_config.NumberColumn(format="%.1f%%"),
                cash_label: st.column_config.NumberColumn(format="%.0f%%"),
                "Proj": st.column_config.NumberColumn(format="%.1f"),
                "Own": st.column_config.NumberColumn(format="%.0f%%"),
                "Sal": st.column_config.NumberColumn(format="$%d"), "Pick": st.column_config.TextColumn(width=40)})
            slot_cols = [s if R["slots"][:k].count(s) == 0 else f"{s}{R['slots'][:k].count(s) + 1}"
                         for k, s in enumerate(R["slots"])]
            out = pd.concat([pd.DataFrame([[name_of[i] for i in ids] for ids in res["ids"]], columns=slot_cols),
                             res[["ev", "win", "cash", "proj", "own", "salary", "source", "in_set"]].round(3)
                             .rename(columns={"ev": "avg_payout", "win": "win_pct", "cash": "cash_pct"})], axis=1)
            st.download_button("⬇️ Download lineups CSV", out.to_csv(index=False).encode(), "slate_lab_lineups.csv",
                               "text/csv")

# ---------------------------------------------------------------- 4. entries
with tab_entries:
    R = st.session_state.get("lab_results")
    if ent is None:
        st.info("Add your entries file to fill your contests.")
    elif not R:
        st.info("Run **Build & sim** first.")
    else:
        e = ent["entries"]
        by_c = st.session_state.get("lab_by_contest", {})
        n_slots = len(R["slots"])
        shared = st.session_state.get(f"lab_shared_{'sd' if showdown else 'main'}", n_slots)
        picks, rows_ = {}, []
        for (cid_, cname), grp in e.groupby(["contest_id", "contest_name"], sort=False):
            Rc = by_c.get(cid_, R)
            rr = Rc["res"]
            ranked = list(rr[rr["in_set"]].sort_values("set_order")["ids"]) + list(rr[~rr["in_set"]]["ids"])
            got = E.pick_for_entries(ranked, grp, shared)
            picks.update(got)
            rows_.append({"Contest": cname, "Entries": len(grp), "Filled": len(got),
                          "Lineups from": "its own run" if cid_ in by_c else f"another run ({Rc['contest'][:30]})"})
        st.dataframe(pd.DataFrame(rows_), hide_index=True, width="stretch")
        if any(r["Lineups from"] != "its own run" for r in rows_):
            st.caption("Contests without their own run use another contest's lineups. Pick the contest on Build & sim "
                       "and run it to tailor its picks to its payouts.")
        short = len(e) - len(picks)
        if short:
            st.warning(f"{short} entries left as they were: not enough different lineups. Build more or allow "
                       "more shared players.")
        used = pd.Series([i for ids in picks.values() for i in ids]).value_counts() / max(len(picks), 1) * 100
        st.markdown(f"**{len(picks)} entries filled** · top exposures: " +
                    ", ".join(f"{name_of[i]} {v:.0f}%" for i, v in used.head(6).items()))
        text = E.fill_entries(ent, picks, players)
        fname = store[ent_kind][0].replace(".csv", "") + "-slatelab.csv"
        st.download_button(f"⬇️ Download upload file ({ent['site']})", text.encode(), fname, "text/csv",
                           type="primary", width="stretch")
        st.caption(f"Upload it on {ent['site']} yourself after a final news check.")
