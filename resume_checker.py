from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

def clean_text(text):
    # Remove special characters and convert to lowercase
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.lower()

def calculate_resume_score(resume_text, job_description):
    # 1. Clean both texts
    clean_resume = clean_text(resume_text)
    clean_jd = clean_text(job_description)
    
    # 2. Create the list of texts
    text_list = [clean_resume, clean_jd]
    
    # 3. Convert text to vectors using TF-IDF
    cv = TfidfVectorizer(stop_words='english')
    count_matrix = cv.fit_transform(text_list)
    
    # 4. Calculate Cosine Similarity
    match_percentage = cosine_similarity(count_matrix)[0][1] * 100
    
    return round(match_percentage, 2)

# --- INPUT AREA ---

# PASTE YOUR RESUME TEXT INSIDE THE TRIPLE QUOTES BELOW
resume = """
Srinatha TD
DevOps Engineer with experience in AWS, CI/CD, Docker, Kubernetes, and Python.
Skilled in Linux, Terraform, Jenkins, and Monitoring tools.
Experience with L&T Technology Services and 4c Pharma Solutions.
Certifications: Linux, Cybersecurity.
"""

# PASTE THE JOB DESCRIPTION INSIDE THE TRIPLE QUOTES BELOW
job_description = """
Looking for a Senior DevOps Engineer.
Must have strong experience with AWS cloud infrastructure (EC2, S3, VPC).
Proficiency in Python and scripting is required.
Experience with containerization tools like Docker and Kubernetes.
Knowledge of CI/CD pipelines using Jenkins.
"""

# --- CALCULATION ---
try:
    score = calculate_resume_score(resume, job_description)
    print("--------------------------------------------------")
    print(f"RESUME MATCH SCORE: {score}%")
    print("--------------------------------------------------")

    if score >= 75:
        print("Result: Excellent Match!")
    elif score >= 50:
        print("Result: Good Match.")
    else:
        print("Result: Low Match. Add more keywords from the JD.")
except Exception as e:
    print(f"An error occurred: {e}")