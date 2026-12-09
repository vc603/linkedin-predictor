#### OPAN 6607 Final Project - Part 2
#### Vivian Caonguyen
#### Streamlit app: Who's a LinkedIn user?

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


#### Page setup
st.set_page_config(page_title="LinkedIn User Predictor", page_icon="💼", layout="wide")

st.title("💼 Who's a LinkedIn User?")
st.markdown("Enter a person's profile to predict whether they use **LinkedIn**. "
            "The prediction comes from a logistic regression model trained on "
            "Pew Research Center social media survey data.")


#### Step 1: Load and clean the data (same steps as Part 1)
def clean_sm(x):
    x = np.where(x == 1, 1, 0)
    return x

@st.cache_data
def load_data():
    s = pd.read_csv("social_media_usage.csv")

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
    return ss

ss = load_data()


#### Step 2: Train the model (same as Part 1)
features = ["income", "education", "parent", "married", "female", "age"]

@st.cache_resource
def train_model(ss):
    y = ss["sm_li"]
    X = ss[features]

    X_train, X_test, y_train, y_test = train_test_split(X,
                                                        y,
                                                        stratify=y,
                                                        test_size=0.2,
                                                        random_state=987)

    lr = LogisticRegression(class_weight="balanced")
    lr.fit(X_train, y_train)
    return lr

lr = train_model(ss)


#### Step 3: User inputs (sidebar)
income_labels = {
    1: "Less than $10,000",
    2: "$10,000 to under $20,000",
    3: "$20,000 to under $30,000",
    4: "$30,000 to under $40,000",
    5: "$40,000 to under $50,000",
    6: "$50,000 to under $75,000",
    7: "$75,000 to under $100,000",
    8: "$100,000 to under $150,000",
    9: "$150,000 or more"
}

educ_labels = {
    1: "Less than high school",
    2: "High school incomplete",
    3: "High school graduate",
    4: "Some college, no degree",
    5: "Two-year associate degree",
    6: "Four-year bachelor's degree",
    7: "Some postgraduate schooling",
    8: "Postgraduate or professional degree"
}

st.sidebar.header("👤 Enter a profile")

income = st.sidebar.selectbox("Household income",
                              options=list(income_labels.keys()),
                              format_func=lambda x: income_labels[x],
                              index=7)

education = st.sidebar.selectbox("Highest level of education",
                                 options=list(educ_labels.keys()),
                                 format_func=lambda x: educ_labels[x],
                                 index=6)

parent = st.sidebar.radio("Parent of a child under 18 at home?", ["No", "Yes"])
married = st.sidebar.radio("Married?", ["Yes", "No"])
gender = st.sidebar.radio("Gender", ["Female", "Male / Other"])
age = st.sidebar.slider("Age", min_value=18, max_value=97, value=42)

# Convert the inputs into the same 0/1 format the model was trained on
person = pd.DataFrame({
    "income": [income],
    "education": [education],
    "parent": [1 if parent == "Yes" else 0],
    "married": [1 if married == "Yes" else 0],
    "female": [1 if gender == "Female" else 0],
    "age": [age]
})


#### Step 4: Make the prediction
prediction = lr.predict(person[features])[0]
probability = lr.predict_proba(person[features])[0][1]

st.subheader("🔮 Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    if prediction == 1:
        st.success("### ✅ LinkedIn user")
    else:
        st.error("### ❌ Not a LinkedIn user")

with col2:
    st.metric("Probability of using LinkedIn", f"{probability:.1%}")

with col3:
    avg_rate = ss["sm_li"].mean()
    st.metric("Average LinkedIn use (all respondents)",
              f"{avg_rate:.1%}",
              delta=f"This profile: {(probability - avg_rate) * 100:+.1f} pts vs. average",
              delta_color="off")

st.progress(float(probability))
st.caption("A person is classified as a LinkedIn user when the probability is 50% or higher.")


#### Step 5: Visuals for the marketing team
st.divider()
st.subheader("📊 Insights for the marketing team")

tab1, tab2, tab3 = st.tabs(["Probability by age",
                            "Usage by income & education",
                            "What drives the prediction"])

# Tab 1: How the probability changes with age for this same profile
with tab1:
    ages = pd.DataFrame({
        "income": income,
        "education": education,
        "parent": person["parent"][0],
        "married": person["married"][0],
        "female": person["female"][0],
        "age": range(18, 98)
    })
    ages["probability"] = lr.predict_proba(ages[features])[:, 1]

    line = (alt.Chart(ages)
            .mark_line(color="#0A66C2", strokeWidth=3)
            .encode(x=alt.X("age", title="Age"),
                    y=alt.Y("probability", title="Probability of using LinkedIn",
                            axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                    tooltip=["age", alt.Tooltip("probability", format=".1%")]))

    cutoff = (alt.Chart(pd.DataFrame({"y": [0.5]}))
              .mark_rule(strokeDash=[5, 5], color="gray")
              .encode(y="y"))

    this_person = (alt.Chart(pd.DataFrame({"age": [age], "probability": [probability]}))
                   .mark_point(size=200, filled=True, color="#C0392B")
                   .encode(x="age", y="probability"))

    st.altair_chart(line + cutoff + this_person, use_container_width=True)
    st.caption("Red dot = the profile you entered. Dashed line = the 50% cut-off. "
               "Keeping everything else the same, LinkedIn use drops as age increases.")

# Tab 2: Actual usage rates in the survey data
with tab2:
    left, right = st.columns(2)

    income_rate = ss.groupby("income", as_index=False).agg(pct_li=("sm_li", "mean"))
    income_rate["selected"] = income_rate["income"] == income

    educ_rate = ss.groupby("education", as_index=False).agg(pct_li=("sm_li", "mean"))
    educ_rate["selected"] = educ_rate["education"] == education

    with left:
        st.markdown("**% who use LinkedIn by income level**")
        income_chart = (alt.Chart(income_rate)
                        .mark_bar()
                        .encode(x=alt.X("income:O", title="Income level (1 = lowest, 9 = highest)"),
                                y=alt.Y("pct_li", title="% LinkedIn users", axis=alt.Axis(format="%")),
                                color=alt.condition("datum.selected", alt.value("#C0392B"), alt.value("#0A66C2")),
                                tooltip=[alt.Tooltip("pct_li", format=".1%", title="% users")]))
        st.altair_chart(income_chart, use_container_width=True)

    with right:
        st.markdown("**% who use LinkedIn by education level**")
        educ_chart = (alt.Chart(educ_rate)
                      .mark_bar()
                      .encode(x=alt.X("education:O", title="Education level (1 = lowest, 8 = highest)"),
                              y=alt.Y("pct_li", title="% LinkedIn users", axis=alt.Axis(format="%")),
                              color=alt.condition("datum.selected", alt.value("#C0392B"), alt.value("#0A66C2")),
                              tooltip=[alt.Tooltip("pct_li", format=".1%", title="% users")]))
        st.altair_chart(educ_chart, use_container_width=True)

    st.caption("Red bar = the income and education level you selected. "
               "LinkedIn use rises sharply with income and education.")

# Tab 3: Model coefficients
with tab3:
    coefs = pd.DataFrame({"feature": features, "coefficient": lr.coef_[0]})
    coefs["direction"] = np.where(coefs["coefficient"] > 0,
                                  "Increases likelihood", "Decreases likelihood")

    coef_chart = (alt.Chart(coefs)
                  .mark_bar()
                  .encode(x=alt.X("coefficient", title="Coefficient (log-odds)"),
                          y=alt.Y("feature", sort="-x", title=""),
                          color=alt.Color("direction",
                                          scale=alt.Scale(domain=["Increases likelihood", "Decreases likelihood"],
                                                          range=["#0A66C2", "#C0392B"]),
                                          legend=alt.Legend(title="")),
                          tooltip=["feature", alt.Tooltip("coefficient", format=".3f")]))
    st.altair_chart(coef_chart, use_container_width=True)
    st.caption("Education and income raise the chance of using LinkedIn. Being older or female lowers it. "
               "Age is measured per year, so its small coefficient adds up over decades.")


#### Footer
st.divider()
st.caption("Model: logistic regression (class_weight='balanced'), trained on 80% of 1,250 survey respondents. "
           "Test accuracy = 72%. Data: Pew Research Center, for educational use only.")
