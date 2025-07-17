# Agentic Data Cleaning Pipeline (Orchestrator-Worker, LLM-powered)

## Overview
This project demonstrates an agentic, modular data cleaning pipeline using the orchestrator-worker pattern, powered by LLMs (ChatGroq) and managed via LangChain and Streamlit. The workflow dynamically analyzes, plans, and executes data cleaning steps on a sample of the Titanic dataset (or your own CSV), with a simple Streamlit UI.

## Features
- **Agentic:** LLM dynamically plans and executes cleaning steps
- **Modular:** Orchestrator, worker, and synthesizer agents
- **Fast:** Uses a small data sample (top 50 rows) for quick, free-tier LLM execution
- **Free resources:** All dependencies are open source; ChatGroq free tier

## How the Agentic Pipeline Works
1. **User uploads data or selects the Titanic sample.**
2. **User enters their ChatGroq API key** in the Streamlit UI.
3. **The app profiles the data** (missing values, types, etc.) and uses the top 50 rows for analysis and cleaning.
4. **The orchestrator LLM** receives the profile and returns a cleaning plan (list of tasks).
5. **Each cleaning task is sent to a worker LLM** for code generation and execution (with validation and before/after preview).
6. **Cleaned columns are merged** and shown to the user, with a download option.

## Project Structure
- `app.py` — Streamlit frontend (UI, user input, and workflow control)
- `orchestrator.py` — LLM-based planner (orchestrator agent, plans cleaning steps)
- `worker.py` — LLM-based cleaning executor (worker agent, generates and runs cleaning code)
- `synthesizer.py` — Combines cleaned results into a final DataFrame
- `utils.py` — Data profiling, sampling, and helper functions
- `requirements.txt` — Project dependencies
- `README.md` — Project documentation

## How to Extend or Customize
- **Add new cleaning logic:**
  - Update the prompt in `worker.py` to provide new examples or allow new libraries.
- **Change the sample size:**
  - Edit the `sample_dataframe` function in `utils.py`.
- **Support more file types:**
  - Update the file upload logic in `app.py`.
- **Add more validation:**
  - Enhance the post-processing and validation logic in `worker.py`.

## Troubleshooting
- **LLM code errors:**
  - The app will show the raw LLM output and error message. Adjust the prompt or retry.
- **Dependency issues:**
  - Ensure all packages in `requirements.txt` are installed. Run `pip install -r requirements.txt`.
- **API key issues:**
  - Make sure your ChatGroq API key is correct and has free tier access.
- **Data mismatch:**
  - The cleaning analysis uses the top 50 rows for speed; preview and analysis will match these rows.

## Setup
1. **Clone the repository**
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

## Usage
- Enter your **ChatGroq API key** in the UI (get one at https://console.groq.com/)
- Upload a CSV file **or** use the built-in Titanic sample
- Click **"Clean Data"**
- View the LLM-generated cleaning plan and cleaned data
- Download the cleaned data as CSV

## Notes
- The app uses the top 50 rows for speed and free LLM usage
- All LLM calls use the ChatGroq free tier (Qwen/Qwen2/Llama3 models)
- No data is sent to paid or proprietary endpoints except via your API key

## License
MIT (free for personal and educational use) 