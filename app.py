import streamlit as st

st.set_page_config(page_title="Odds Board", page_icon="🎯", layout="centered")

from common import require_password  # noqa: E402

require_password()

page = st.navigation([
    st.Page("odds_board.py", title="Odds Board", icon="🎯", default=True),
    st.Page("projections.py", title="Projections", icon="📊"),
    st.Page("slate_lab.py", title="Slate Lab", icon="🧪"),
], position="top")
page.run()
