# =====================================================
# DecodeLabs - Artificial Intelligence
# Project 3: AI Recommendation Logic
# Tech Stack Recommender
# Batch: 2026
# =====================================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("🚀 DecodeLabs - Project 3: Tech Stack Recommender")
print("="*60)

# ====================== DATASET ======================
data = {
    'Role': [
        'Data Scientist', 'Machine Learning Engineer', 'Backend Developer',
        'DevOps Engineer', 'Full Stack Developer', 'Cloud Engineer',
        'Data Analyst', 'Software Engineer', 'AI Engineer'
    ],
    'Skills': [
        'Python, SQL, Machine Learning, Data Analysis, Statistics',
        'Python, TensorFlow, PyTorch, Deep Learning, Algorithms',
        'Java, Python, SQL, APIs, Spring Boot, Databases',
        'AWS, Docker, Kubernetes, CI/CD, Linux, Python',
        'JavaScript, React, Node.js, Python, MongoDB',
        'AWS, Azure, Docker, Kubernetes, Terraform',
        'Python, SQL, Excel, Data Visualization, Statistics',
        'Java, Python, Problem Solving, Data Structures',
        'Python, TensorFlow, PyTorch, Machine Learning, NLP'
    ]
}

df = pd.DataFrame(data)

# ====================== RECOMMENDATION FUNCTION ======================
def recommend_tech_stack(user_skills, top_n=3):
    # Combine user skills with all roles
    all_skills = df['Skills'].tolist() + [' '.join(user_skills)]
    
    # Convert text to vectors using TF-IDF
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(all_skills)
    
    # Calculate similarity
    user_vector = vectors[-1]  # Last one is user
    similarities = cosine_similarity(user_vector, vectors[:-1]).flatten()
    
    # Get top recommendations
    df['Similarity'] = similarities
    recommendations = df.nlargest(top_n, 'Similarity')
    
    print(f"\n✅ Based on your skills: {', '.join(user_skills)}")
    print("\n🎯 Top Recommendations:\n")
    
    for i, row in recommendations.iterrows():
        print(f"{i+1}. **{row['Role']}**")
        print(f"   Match Score: {row['Similarity']*100:.1f}%")
        print(f"   Key Skills: {row['Skills'][:100]}...\n")

# ====================== MAIN PROGRAM ======================
print("Welcome to Tech Stack Recommender!")
print("Enter your skills (separated by comma)")

user_input = input("\nYour Skills: ").strip()
user_skills = [skill.strip() for skill in user_input.split(',')]

if len(user_skills) < 2:
    print("Please enter at least 2 skills!")
else:
    recommend_tech_stack(user_skills, top_n=3)

print("="*60)
print("🎉 Project 3 Completed Successfully!")