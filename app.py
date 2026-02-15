from flask import Flask, request, render_template
import psycopg2
import os
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

conn = psycopg2.connect(
    dbname="resume_analyzer",
    user="dvenkatramana",
    password="",
    host="localhost",
    port="5432"
)
cur = conn.cursor()


def extract_text_from_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text.lower()


def compute_similarity(resume_text, job_desc):
    documents = [resume_text, job_desc]
    tfidf = TfidfVectorizer()
    matrix = tfidf.fit_transform(documents)
    score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return float(round(score * 100, 2))


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        job_desc = request.form.get("job_desc", "").lower()
        file = request.files.get("resume")

        if file and file.filename != "":
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            resume_text = extract_text_from_pdf(path)
            score = compute_similarity(resume_text, job_desc)

            cur.execute(
                "INSERT INTO results (filename, skills, matched, score) VALUES (%s,%s,%s,%s)",
                (file.filename, "", "", score)
            )
            conn.commit()

    cur.execute("SELECT * FROM results ORDER BY score DESC")
    data = cur.fetchall()

    return render_template("index.html", results=data)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
