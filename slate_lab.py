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
sport = E.infer_sport(ent["slots"]) if ent else None
label_of = {r.id: f"{r.name} ({r.pos or '?'}, ${(r.salary or 0) / 1000:.1f}K)" for r in players.itertuples()}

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
        c1, c2 = st.columns(2)
        field_size = c1.number_input("Contest size (entries)", 2, 1000, 20, key="lab_field")
        n_build = c2.number_input("Lineups to build", 10, 300, 80, step=10, key="lab_nbuild",
                                  help="About 6 per second.")
        use_uni = st.toggle("Also test Sim Savant's lineups that contain the core", value=uni is not None,
                            disabled=uni is None, key="lab_use_uni")
        with st.expander("Advanced"):
            noise = st.slider("Build variety (projection randomness)", 0.0, 0.5, 0.2, 0.05, key="lab_noise")
            cap = E.CAPS.get((site, sport), 60000 if site == "FanDuel" else 50000)
            min_sal = st.slider("Minimum salary", int(cap * 0.9), cap, int(cap * 0.97), 100, key="lab_minsal")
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
            mpt = E.MAX_PER_TEAM[site]
            with st.status("Working...", expanded=True) as status:
                st.write(f"Building {n_build} lineups around the core...")
                built = E.build_lineups(players, slots, cap, mpt, core, fade, int(n_build), noise, min_sal)
                if not built:
                    status.update(label="That core doesn't fit under the cap with these settings.", state="error")
                    st.stop()
                cands = {frozenset(l): (l, "Built") for l in built}
                if use_uni and uni is not None:
                    mask = E.contains_all(uni, core) & ~uni["ids"].map(lambda ids: any(f in ids for f in fade)).to_numpy()
                    pool = uni[mask].sort_values(E.rank_key(uni, "p90"), ascending=False).head(150)
                    for ids in pool["ids"]:
                        ordered = E.order_for_slots(ids, players, slots)
                        if ordered and frozenset(ordered) not in cands:
                            cands[frozenset(ordered)] = (ordered, "Sim Savant")
                    st.write(f"Added {len(pool)} Sim Savant lineups with the core.")
                st.write("Building the field from projected ownership...")
                field = E.build_field(players, slots, cap, mpt, 400)
                st.write(f"Simming {len(cands)} lineups vs {field_size - 1} opponents, {n_sims:,} times...")
                lineups = [v[0] for v in cands.values()]
                res = E.contest_sim(lineups, field, players, sport, int(field_size), int(n_sims),
                                    model={"cv": cv, "team": corr_t, "game": corr_g})
                res["ids"] = lineups
                res["source"] = [v[1] for v in cands.values()]
                pi = players.set_index("id")
                res["salary"] = [pi.loc[list(l), "salary"].sum() for l in lineups]
                res["proj"] = [pi.loc[list(l), "proj"].sum() for l in lineups]
                res["own"] = [pi.loc[list(l), "own"].fillna(0).sum() for l in lineups]
                res = res.sort_values(["win", "cash"], ascending=False).reset_index(drop=True)
                st.session_state.lab_results = {"res": res, "field_size": int(field_size), "slots": slots,
                                                "key": digest(store["projections"][1], *core)}
                status.update(label=f"Done: {len(res)} lineups simmed", state="complete", expanded=False)

        R = st.session_state.get("lab_results")
        if R:
            res = R["res"]
            best = res.iloc[0]
            st.subheader("Best lineup")
            st.markdown(f"Wins **{best['win']:.1f}%** of {R['field_size']}-entry contests "
                        f"(a random entry wins {100 / R['field_size']:.1f}%) · top 20% in {best['cash']:.0f}% · "
                        f"proj {best['proj']:.1f} · own {best['own']:.0f}% · ${best['salary']:,.0f} · {best['source']}")
            pi = players.set_index("id")
            st.dataframe(pd.DataFrame({"Slot": R["slots"], "Player": [pi.at[i, "name"] for i in best["ids"]],
                                       "Team": [pi.at[i, "team"] for i in best["ids"]],
                                       "Sal": [pi.at[i, "salary"] for i in best["ids"]],
                                       "Proj": [pi.at[i, "proj"] for i in best["ids"]],
                                       "Own": [pi.at[i, "own"] for i in best["ids"]]}),
                         hide_index=True, width="stretch",
                         column_config={"Sal": st.column_config.NumberColumn(format="$%d"),
                                        "Proj": st.column_config.NumberColumn(format="%.1f"),
                                        "Own": st.column_config.NumberColumn(format="%.0f%%")})

            st.subheader("All lineups")
            core_set = set(core)
            show = pd.DataFrame({
                "Win": res["win"], "Top 20%": res["cash"], "Proj": res["proj"], "Own": res["own"],
                "Sal": res["salary"], "From": res["source"],
                "Players (besides core)": res["ids"].map(lambda ids: ", ".join(name_of[i] for i in ids if i not in core_set)),
            })
            st.dataframe(show.head(100), hide_index=True, width="stretch", height=420, column_config={
                "Win": st.column_config.NumberColumn(format="%.1f%%"),
                "Top 20%": st.column_config.NumberColumn(format="%.0f%%"),
                "Proj": st.column_config.NumberColumn(format="%.1f"),
                "Own": st.column_config.NumberColumn(format="%.0f%%"),
                "Sal": st.column_config.NumberColumn(format="$%d")})
            slot_cols = [s if R["slots"][:k].count(s) == 0 else f"{s}{R['slots'][:k].count(s) + 1}"
                         for k, s in enumerate(R["slots"])]
            out = pd.concat([pd.DataFrame([[name_of[i] for i in ids] for ids in res["ids"]], columns=slot_cols),
                             res[["win", "cash", "proj", "own", "salary", "source"]].round(2)
                             .rename(columns={"win": "win_pct", "cash": "top20_pct"})], axis=1)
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
        summ = e.groupby(["contest_id", "contest_name"], sort=False).size().reset_index(name="Entries")
        st.dataframe(summ[["contest_name", "Entries"]].rename(columns={"contest_name": "Contest"}),
                     hide_index=True, width="stretch")
        n_slots = len(R["slots"])
        shared = st.slider("Most players two lineups in the same contest can share", 1, n_slots - 1,
                           max(1, n_slots - 3), key="lab_shared",
                           help="Only matters when you have several entries in one contest.")
        picks = E.pick_for_entries(list(R["res"]["ids"]), e, shared)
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
