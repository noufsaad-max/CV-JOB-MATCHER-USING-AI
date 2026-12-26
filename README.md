
# CV Job Matcher Using AI

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![AI](https://img.shields.io/badge/Artificial_Intelligence-7C3AED?style=for-the-badge)
![NLP](https://img.shields.io/badge/NLP-2563EB?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-109D58?style=for-the-badge)

## Project Overview

CV Job Matcher Using AI is an intelligent web application designed to analyze and compare candidate resumes with job descriptions using Artificial Intelligence, Natural Language Processing (NLP), and Machine Learning.

The system uses Doc2Vec to generate document embeddings and Cosine Similarity to calculate how closely a resume matches a job description.

This project was developed as a graduation project in Information Technology and Computing at the Arab Open University.

## Project Objectives

- Simplify the resume screening process.
- Identify semantic similarities between CVs and job descriptions.
- Provide automated document matching.
- Support data-driven recruitment decisions.
- Demonstrate practical applications of NLP.

## Key Features

- PDF resume and job description upload.
- Automatic PDF text extraction.
- AI-powered document similarity analysis.
- Doc2Vec document embeddings.
- Real-time similarity score.
- Job posting data visualization.
- Flask REST API.
- User-friendly web interface.

## AI Workflow

![AI Workflow](./ai-workflow.png)

## How It Works

1. The user uploads a CV and a job description in PDF format.
2. PyPDF2 extracts text from both documents.
3. The trained Doc2Vec model converts text into numerical vectors.
4. Cosine Similarity measures the semantic relationship between both documents.
5. The Flask backend returns the matching score.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Flask | Web application and REST API |
| Gensim | Natural Language Processing |
| Doc2Vec | Document embeddings |
| NLTK | NLP toolkit |
| NumPy | Mathematical calculations |
| Pandas | Data analysis |
| PyPDF2 | PDF text extraction |
| HTML | Web interface |
| CSS | Interface styling |


### Cosine Similarity

Cosine Similarity measures the similarity between two vectors based on the angle between them.

The calculated similarity score is multiplied by 100 and returned to the user.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Main application interface |
| GET | `/job-title-data` | Retrieve agency and job posting statistics |
| POST | `/compare` | Compare two PDF documents |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/noufsaad-max/CV-JOB-MATCHER-USING-AI.git
cd CV-JOB-MATCHER-USING-AI
```

### 2. Install dependencies

```bash
pip install flask flask-cors PyPDF2 gensim numpy pandas nltk joblib
```

### 3. Prepare the required files

Make sure the following files are available:

- `doc2vec.pkl`
- `train.csv`
- `templates/index.html`

### 4. Run the application

```bash
python app.py
```

### 5. Open the application

```text
http://127.0.0.1:5000
```

## Future Enhancements

- Transformer-based models such as BERT.
- Multilingual resume analysis.
- Automated skill extraction.
- Candidate ranking.
- AI-powered resume recommendations.
- Advanced recruitment dashboards.
- Cloud deployment.
- Agentic AI integration.

## Limitations

The matching score represents document similarity, not a hiring probability or a definitive assessment of candidate qualifications.

## Author

**Nouf Alghamdi**

Information Technology & Computing Graduate

Passionate about Artificial Intelligence, Agentic AI, Machine Learning, and Digital Transformation.

[![GitHub](https://img.shields.io/badge/GitHub-noufsaad--max-181717?style=for-the-badge&logo=github)](https://github.com/noufsaad-max)

---

Developed as an AI graduation project.
