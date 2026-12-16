# Supply Chain Resume Checker

An AI agent that checks a resume against a job description and shows which requirements are **met**, **partly** met or **unmet**, with evidence.

**Live demo:** (https://job-match-agent-t1jj.onrender.com/)
(Free hosting: the first load can be slow. Use only sample or anonymised resumes.)

## Why
A skill listed on a resume is not proof of use. When a skill is only listed or implied, the agent asks the candidate about it before judging.

## How it works
1. The app reads the resume PDF and pulls requirements from the job description. You can edit them.
2. The model picks one tool at a time, and the code runs it:
   - `ask_user`: ask about unclear experience (up to 3 questions)
   - `record_assessment`: save a label and a supporting quote
   - `finish`: end, only when every requirement is assessed
3. Quotes that are not in the resume or your answers are rejected.

## Tech
Python, LangChain, Gemini, Streamlit, pdfplumber, Render

## Run locally
```
pip install -r requirements.txt
```
Add `GEMINI_API_KEY=your_key` to a `.env` file, then:
```
streamlit run app.py
```

## Evaluation
A single-call baseline (`baseline.py`) was compared with my own labels on 10 synthetic resume and job pairs (30 requirements): 24/30
This is a development result: the prompt and labels were adjusted on these same pairs. The agent has not been scored yet.

## Tracing with LangSmith
I used LangSmith locally to see which tool the model chose at each step and why a quote was rejected.

![LangSmith trace of one resume check](images/langsmith-trace.png)

Tracing is switched off in the deployed demo, so resumes entered there are not sent to LangSmith.

## Limitations
- A quote can be real but still not justify the label.
- Scanned PDFs have no readable text.
- The free Gemini tier has rate limits and may use inputs to improve Google's products.
- The 3-analysis limit resets on page refresh.
