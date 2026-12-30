import pandas as pd
import streamlit as st

from export_model import train

st.set_page_config(page_title="BNPL Default Risk", page_icon="💳")


@st.cache_resource
def get_model():
    return train()[0]


st.title("💳 BNPL Default Risk")
st.caption("Course project demo. Not for real lending decisions.")

model = get_model()

age = st.number_input("Age", 18, 80, 28)
job = st.selectbox("Employment status",
                   ["employed", "student", "freelancer", "unemployed"],
                   format_func=str.title)
income = st.number_input("Annual income (USD)", 1, 200_000, 12_000, step=1000)
credit = st.slider("Credit score", 300, 850, 570)
loans = st.number_input("Active BNPL loans", 0, 10, 4)
debt = st.number_input("Total BNPL debt (USD)", 0, 5000, 800, step=50)
late = st.selectbox("Late payment history", ["no", "yes"], format_func=str.title)
shop = st.selectbox("Most frequent shopping category",
                    ["fashion", "electronics", "home/furniture", "travel",
                     "groceries/essentials"], format_func=str.title)
avg = st.number_input("Average transaction value (USD)", 1, 2000, 300, step=10)

if st.button("Predict risk", type="primary"):
    customer = pd.DataFrame([{
        "Age": age, "Employment_Status": job, "Income_USD": income,
        "Credit_Score": credit, "Total_BNPL_Active_Loans": loans,
        "Total_BNPL_Debt_USD": debt, "Late_Payment_History": late,
        "Shopping_Category_Most_Frequent": shop,
        "Average_Transaction_Value_USD": avg,
    }])
    risk = model.predict(customer)[0]
    show = {"Low": st.success, "Medium": st.warning, "High": st.error}[risk]
    show(f"Predicted risk: {risk}")

    probs = dict(zip(model.classes_, model.predict_proba(customer)[0]))
    for level in ["Low", "Medium", "High"]:
        st.progress(float(probs[level]), text=f"{level}: {probs[level]:.1%}")
