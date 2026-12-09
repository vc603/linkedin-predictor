### Streamlit main
### OPAN 6607 Final Project - Part 2
### Vivian Caonguyen

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import base64

# Adding LinkedIn logo to the app banner
def get_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

logo = get_base64("in-logo/InBug-White.png")
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="LinkedIn Predictor", page_icon="🔍", layout="wide")

####### Banner

st.markdown(f"""
<div style="background-color:#4F6D7A;
            padding:45px 40px;
            border-radius:12px;
            border-bottom:6px solid #DD6E42;
            margin-bottom:25px;
            display:flex;
            justify-content:space-between;
            align-items:center;">
    <div>
        <p style="color:#FFFFFF; margin:0; font-size:44px; font-weight:700;">Who's a LinkedIn User?</p>
        <p style="color:#EAEFF2; font-size:18px; margin:10px 0 0 0;">
            A machine learning tool that helps the marketing team find its LinkedIn audience
        </p>
    </div>
    <img src="data:image/png;base64,{logo}" style="height:90px;">
</div>
""", unsafe_allow_html=True)


####### 1. Read in data and clean it (from my Part 1 notebook)

s = pd.read_csv("social_media_usage.csv")

def clean_sm(x):
    x = np.where(x == 1, 1, 0)
    return x

ss = pd.DataFrame({
    "sm_li": clean_sm(s["web1h"]),
    "income": np.where(s["income"] > 9, np.nan, s["income"]),
    "education": np.where(s["educ2"] > 8, np.nan, s["educ2"]),
    "parent": np.where(s["par"] == 1, 1,
                       np.where(s["par"] == 2, 0, np.nan)),
    "married": np.where(s["marital"] == 1, 1,
                        np.where(s["marital"] < 8, 0, np.nan)),
    "female": np.where(s["gender"] == 2, 1,
                       np.where(s["gender"] < 4, 0, np.nan)),
    "age": np.where(s["age"] > 98, np.nan, s["age"])
})

ss = ss.dropna()


####### 2. Build the logistic regression model (from my Part 1 notebook)

y = ss["sm_li"]
X = ss[["income", "education", "parent", "married", "female", "age"]]

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    stratify = y,
                                                    test_size = 0.2,
                                                    random_state = 42)

log_regress = LogisticRegression(class_weight="balanced")
log_regress.fit(X_train, y_train)


####### 3. Add interactive dropdown selection boxes and slider for user inputs

st.markdown("### Enter in a user's information:")

income_options = ("Less than $10,000",
                  "$10,000 to under $20,000",
                  "$20,000 to under $30,000",
                  "$30,000 to under $40,000",
                  "$40,000 to under $50,000",
                  "$50,000 to under $75,000",
                  "$75,000 to under $100,000",
                  "$100,000 to under $150,000",
                  "$150,000 or more")

education_options = ("Less than high school",
                     "High school incomplete",
                     "High school graduate",
                     "Some college, no degree",
                     "Two-year associate degree",
                     "Four-year bachelor's degree",
                     "Some postgraduate schooling, no degree",
                     "Postgraduate or professional degree")

income_answer = st.selectbox(label="What is your household income?",
                             options=income_options,
                             index=7)

education_answer = st.selectbox(label="What is your highest level of education?",
                                options=education_options,
                                index=6)

parent_answer = st.selectbox(label="Are you a parent of a child under 18 living in your home?",
                             options=("No", "Yes"))

married_answer = st.selectbox(label="Are you married?",
                              options=("Yes", "No"))

gender_answer = st.selectbox(label="What is your gender?",
                             options=("Female", "Male", "Other"))

age = st.slider("What is your age?", min_value=18, max_value=97, value=42)

st.divider()                                      

# Convert the answers into the numbers the model was trained on
# (the position in the list + 1 matches the survey codes 1-9 and 1-8)
person = pd.DataFrame({
    "income": [income_options.index(income_answer) + 1],
    "education": [education_options.index(education_answer) + 1],
    "parent": [1 if parent_answer == "Yes" else 0],
    "married": [1 if married_answer == "Yes" else 0],
    "female": [1 if gender_answer == "Female" else 0],
    "age": [age]
})

prediction = log_regress.predict(person)[0]
probability = log_regress.predict_proba(person)[0][1]


####### 4. Add interactive submission button to show the prediction

st.markdown("### Prediction")

if st.button("Click to predict"):
    if prediction == 1:
        st.success("This person is classified as a LinkedIn user ✅")
    else:
        st.error("This person is classified as NOT a LinkedIn user ❌")

    st.write("Probability this person uses LinkedIn:", round(probability * 100, 1), "%")

st.divider()                                      


####### 5. Build a dashboard of plots: side by side with check boxes to show but user's can hide

st.markdown("### Insights for the Marketing Team 📊")

col1, col2, col3 = st.columns(3)

with col1:
    if st.checkbox("Show how the probability changes with age", key="plot1", value=True):
        ages = pd.DataFrame({
            "income": person["income"][0],
            "education": person["education"][0],
            "parent": person["parent"][0],
            "married": person["married"][0],
            "female": person["female"][0],
            "age": range(18, 98)
        })
        ages["prob_li"] = log_regress.predict_proba(ages[X.columns])[:, 1]

        alt_plot = alt.Chart(ages).mark_line(color="#4F6D7A", strokeWidth=3).encode(
            x=alt.X("age", title="Age", scale=alt.Scale(domain=[18, 97])),
            y=alt.Y("prob_li", title="Probability of using LinkedIn",
                    axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("age", title="Age"),
                     alt.Tooltip("prob_li", title="Probability of using LinkedIn", format=".1%")]
        )

        st.altair_chart(alt_plot, use_container_width=True)
        st.caption("Same profile as above, with only age changing.")

with col2:
    if st.checkbox("Show LinkedIn usage by income", key="plot2", value=True):
        income_rate = ss.groupby("income", as_index=False).agg(pct_li=("sm_li", "mean"))

        alt_plot = alt.Chart(income_rate).mark_bar(color="#4F6D7A").encode(
            x=alt.X("income:O", title="Income level", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pct_li", title="% who use LinkedIn", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("income:O", title="Income level"),
         alt.Tooltip("pct_li", title="% who use LinkedIn", format=".1%")])

        st.altair_chart(alt_plot, use_container_width=True)
        st.caption("Income level: 1 = less than \\$10k, 9 = \\$150k or more")

with col3:
    if st.checkbox("Show LinkedIn usage by education", key="plot3", value=True):
        education_rate = ss.groupby("education", as_index=False).agg(pct_li=("sm_li", "mean"))

        alt_plot = alt.Chart(education_rate).mark_bar(color="#DD6E42").encode(
            x=alt.X("education:O", title="Education level", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pct_li", title="% who use LinkedIn", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("education:O", title="Education level"),
         alt.Tooltip("pct_li", title="% who use LinkedIn", format=".1%")])

        st.altair_chart(alt_plot, use_container_width=True)
        st.caption("Education level: 1 = less than high school, 8 = postgraduate degree")


st.divider()                                       


####### 6. Key takeaways for the marketing team

st.markdown("### ⭐️ Key Takeaways For Future Marketing Promotions Using LinkedIn ⭐️")
st.markdown("""
- **Education and income** are the strongest predictors of LinkedIn use.
- **Younger adults** are more likely to use LinkedIn; probability drops steadily with age.
- **Best LinkedIn target:** college-educated, higher-income professionals under ~60.
- For older or lower-income segments, other platforms may reach more customers.
""")
