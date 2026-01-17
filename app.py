# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# 1. Load data
# -------------------------------
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

df = load_data("data/processed/ASSISTMENTS_mini.csv")

# -------------------------------
# 2. Prepare recommender (no pickling issues)
# -------------------------------
@st.cache_data
def prepare_recommender(df):
    # Step 1: Identify weak skills
    incorrect_answers = df[df['correct'] == 0]
    student_weak_skills = (
        incorrect_answers.groupby('user_id')['skill_id']
        .apply(lambda x: ','.join(map(str, x.dropna().unique())))
        .reset_index()
    )
    student_weak_skills.rename(columns={'skill_id': 'weak_skills'}, inplace=True)

    # Step 2: Prepare resources
    resource_skills = df[['problem_id', 'skill_id']].drop_duplicates()
    resource_skills['skill_id'] = resource_skills['skill_id'].astype(str)

    # Step 3: TF-IDF
    combined_skills = pd.concat([student_weak_skills['weak_skills'], resource_skills['skill_id']], axis=0).fillna('')
    vectorizer = TfidfVectorizer()
    skills_tfidf = vectorizer.fit_transform(combined_skills)

    # Split back
    student_skills_tfidf = skills_tfidf[:len(student_weak_skills)]
    resource_skills_tfidf = skills_tfidf[len(student_weak_skills):]

    # Cosine similarity (convert to dense NumPy array to avoid pickling issues)
    similarity_matrix = cosine_similarity(student_skills_tfidf, resource_skills_tfidf)
    similarity_matrix = np.array(similarity_matrix)  # ✅ Make picklable

    return student_weak_skills, resource_skills, similarity_matrix

student_weak_skills, resource_skills, similarity_matrix = prepare_recommender(df)

# -------------------------------
# 3. Recommendation function
# -------------------------------
def recommend_resources(student_id, top_n=5):
    if student_id not in student_weak_skills['user_id'].values:
        st.warning(f"Student ID {student_id} not found.")
        return pd.DataFrame()
    
    student_idx = student_weak_skills[student_weak_skills['user_id'] == student_id].index[0]
    sim_scores = list(enumerate(similarity_matrix[student_idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_indices = [i[0] for i in sim_scores[:top_n]]
    recommended = resource_skills.iloc[top_indices].copy()
    return recommended

# -------------------------------
# 4. Streamlit UI
# -------------------------------
st.title("📚 Weak Skill Problem Recommender")

student_id = st.number_input("Enter Student ID:", min_value=1, step=1)
top_n = st.slider("Number of recommendations:", 1, 10, 5)

if st.button("Get Recommendations"):
    recommendations = recommend_resources(student_id, top_n)
    
    if not recommendations.empty:
        # Skill mapping
        skill_mapping = {85.0: "Algebra", 90.0: "Geometry", 101.0: "Probability"}
        recommendations['skill_id'] = recommendations['skill_id'].astype(float)
        recommendations['skill_name'] = recommendations['skill_id'].map(skill_mapping).fillna("Unknown Skill")

        st.subheader("Recommended Problems")
        st.dataframe(recommendations[['problem_id', 'skill_name']])

        # For bar chart, we need numeric values
        chart_data = pd.DataFrame({'Count': np.ones(len(recommendations))}, index=recommendations['problem_id'].astype(str))
        st.bar_chart(chart_data)
    else:
        st.info("No recommendations found for this student.")
