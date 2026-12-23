import os

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.tools import (
    ArxivQueryRun,
    DuckDuckGoSearchRun,
    WikipediaQueryRun,
)
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_groq import ChatGroq

load_dotenv()
st.set_page_config(page_title="Research search")

with st.form("search_form", border=False):
    search_column, button_column = st.columns([5, 1], vertical_alignment="bottom")
    with search_column:
        query = st.text_input(
            "Search",
            placeholder="What would you like to find?",
            label_visibility="collapsed",
        )
    with button_column:
        submitted = st.form_submit_button(
            "Search",
            type="primary",
            width="stretch",
        )

if submitted:
    query = query.strip()
    if not query:
        st.warning("Enter a question to search.")
    elif not os.getenv("GROQ_API_KEY"):
        st.error("Set GROQ_API_KEY in your .env file or environment variables.")
    else:
        tools = [
            DuckDuckGoSearchRun(name="web_search"),
            ArxivQueryRun(
                api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
            ),
            WikipediaQueryRun(
                api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
            ),
        ]
        llm = ChatGroq(
            api_key=os.environ["GROQ_API_KEY"],
            model="qwen/qwen3.8-27b",
        )
        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt="You are a helpful research assistant. Use search tools when useful.",
        )

        with st.spinner("Searching..."):
            result = agent.invoke({"messages": [{"role": "user", "content": query}]})
            st.markdown(result["messages"][-1].content)
