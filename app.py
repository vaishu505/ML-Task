
import streamlit as st
import pickle

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)

# Load model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("📧 Email Spam Detection")
st.write("Machine Learning based Spam Message Classifier")

st.divider()

st.subheader("Enter your email message")

message = st.text_area(
    "Email content",
    placeholder="Paste your email message here..."
)

if st.button("Check Email", type="primary"):

    if message.strip():

        prediction = model.predict([message])[0]

        probability = model.predict_proba([message])[0]

        if prediction == "spam":
            st.error("🚨 SPAM EMAIL DETECTED!")
        else:
            st.success("✅ THIS LOOKS LIKE A NORMAL EMAIL")

        st.write("Prediction confidence:")
        st.progress(float(max(probability)))

    else:
        st.warning("Please enter an email message.")

st.divider()

st.caption("Built using Python, TF-IDF and Naive Bayes.")
