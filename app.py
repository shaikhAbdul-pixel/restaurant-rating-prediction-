import streamlit as st
import pickle
import pandas as pd

# ===============================
# Page Configuration
# ===============================
st.set_page_config(
    page_title="Restaurant Rating Prediction",
    page_icon="🍽️",
    layout="centered"
)

# ===============================
# Custom CSS for Dashboard UI
# ===============================
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.big-card {
    padding: 20px;
    border-radius: 15px;
    background-color: white;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
.center {
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# Load Model & Vectorizer
# ===============================
model = pickle.load(open("rating_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ===============================
# Session State for Chart
# ===============================
if "ratings" not in st.session_state:
    st.session_state["ratings"] = []

# ===============================
# Title Section
# ===============================
st.markdown(
    "<h1 class='center' style='color:#ff4b4b;'>🍽️ Restaurant Rating Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='center'>AI based Yelp Review Analyzer (1 ⭐ to 5 ⭐)</p>",
    unsafe_allow_html=True
)

st.divider()

# ===============================
# Review Input
# ===============================
st.markdown("<div class='big-card'>", unsafe_allow_html=True)
review = st.text_area("✍️ Enter your restaurant review here:")
st.markdown("</div>", unsafe_allow_html=True)

# ===============================
# Suggestion Logic
# ===============================
def get_suggestion(rating):
    if rating <= 2:
        return (
            "❌ Bad Experience",
            "Food or service quality seems poor 😕",
            "👉 You can try another restaurant or visit at a different time."
        )
    elif rating == 3:
        return (
            "⚠️ Average Experience",
            "Mixed or average feedback detected 🤔",
            "👉 Try a different dish or give it one more chance."
        )
    else:
        return (
            "✅ Good Experience",
            "Positive feedback detected 😄",
            "👉 You can confidently visit this restaurant again!"
        )

# ===============================
# Prediction Button
# ===============================
if st.button("⭐ Predict Rating"):
    if review.strip() == "":
        st.warning("Please enter a review first!")
    else:
        review_vector = vectorizer.transform([review])
        prediction = model.predict(review_vector)
        rating = int(prediction[0])

        st.session_state["ratings"].append(rating)

        # Rating Card
        st.markdown(f"""
        <div class="big-card center">
            <h2>⭐ Predicted Rating</h2>
            <h1 style="color:#ff4b4b;">{rating} / 5</h1>
        </div>
        """, unsafe_allow_html=True)

        title, reason, suggestion = get_suggestion(rating)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            <div class="big-card">
                <h3>{title}</h3>
                <p><b>🧠 Reason:</b> {reason}</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="big-card">
                <h3>💡 Suggestion</h3>
                <p>{suggestion}</p>
            </div>
            """, unsafe_allow_html=True)

# ===============================
# Rating Chart
# ===============================
st.subheader("📊 Rating Distribution")

if len(st.session_state["ratings"]) > 0:
    df = pd.DataFrame(st.session_state["ratings"], columns=["Rating"])
    chart_data = df["Rating"].value_counts().sort_index()
    st.bar_chart(chart_data)
else:
    st.info("No ratings yet. Predict reviews to see the chart.")

st.divider()

# ===============================
# Footer
# ===============================
st.markdown(
    "<p class='center' style='font-size:12px;'>Made with ❤️ using Yelp Dataset & Machine Learning</p>",
    unsafe_allow_html=True
)
