# IT Troubleshooting Assistant (LangGraph)

Diagnoses a problem, suggests a solution, retries with a different one and escalates to IT after three failures.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Set `GROQ_API_KEY` as an environment variable or Streamlit secret. Without it, an offline keyword demo mode is used.
