# Streamlit UI for Mental Health Chatbot
import streamlit as st
from chatbot import Chatbot
from sentiment_analysis import analyze_sentiment
import json
import pathlib

st.set_page_config(page_title="Mental Health Support Chatbot", layout="centered")

BASE = pathlib.Path(__file__).parent

# Load wellness tips
tips_file = BASE / "data" / "wellness_tips.json"
try:
    with open(tips_file, "r", encoding="utf-8") as f:
        WELLNESS_TIPS = json.load(f)
except Exception:
    WELLNESS_TIPS = {
        "general": [
            "Take 5 deep breaths.",
            "Try a short walk outdoors.",
            "Talk to a friend or family member."
        ]
    }

st.title("Mental Health Support Chatbot")
st.write("This chatbot offers empathetic responses and wellness tips. Not a replacement for professional help.")

name = st.text_input("Your name (optional)")
mood = st.radio("How are you feeling right now?", ("Good", "Okay", "Bad", "Stressed", "Anxious"))
st.sidebar.header("Mood Tracker")
if "history" not in st.session_state:
    st.session_state.history = []

if st.sidebar.button("Show mood history"):
    st.sidebar.write(st.session_state.history)

user_input = st.text_area("Describe what's on your mind", height=150)
if st.button("Send"):
    if not user_input.strip():
        st.warning("Please type a message.")
    else:
        polarity, subjectivity = analyze_sentiment(user_input)
        bot = Chatbot()
        response = bot.get_response(user_input, mood=mood, sentiment=(polarity, subjectivity))
        st.markdown(f"**Bot:** {response}")
        # Suggest wellness tips based on sentiment
        if polarity < -0.2:
            st.info("Here are some wellness tips you may find helpful:")
            for tip in WELLNESS_TIPS.get("general", [])[:3]:
                st.write(f"- {tip}")

        # log
        st.session_state.history.append({"name": name, "mood": mood, "input": user_input, "bot": response})
