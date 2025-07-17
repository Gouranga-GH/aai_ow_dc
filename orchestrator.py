import os
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

# Orchestrator function: uses LLM to generate a cleaning plan

def get_cleaning_plan(data_profile: dict, data_sample, groq_api_key: str, model: str = "llama3-8b-8192"):
    """
    Given a data profile and a sample of the data, use the LLM to generate a structured cleaning plan.
    Returns a list of cleaning tasks (as dicts).
    """
    # Set up the LLM API key and model
    os.environ["GROQ_API_KEY"] = groq_api_key
    llm = ChatGroq(model=model)

    # Prepare the prompt for the LLM
    # The prompt instructs the LLM to output a JSON list of cleaning tasks, each with column, operation, and details
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(
            content="""
You are a data cleaning expert. Given a data profile and a sample of the data, generate a structured plan for cleaning the data. 
Output a JSON list where each item is a cleaning task with these fields:
- column: the column name
- operation: the cleaning operation (e.g., fill_missing, encode, remove_outliers, drop_column, etc.)
- details: a short description of what to do and why
Only include columns that require cleaning. Be concise and practical.
"""
        ),
        HumanMessage(
            content=(
                "Data profile (JSON):\n" + json.dumps(data_profile, indent=2) +
                "\n\nSample data (first 3 rows):\n" + data_sample.head(3).to_csv(index=False)
            )
        )
    ])

    # Render the prompt to a list of messages for the LLM
    messages = prompt.format_messages()
    # Call the LLM to get the cleaning plan
    response = llm.invoke(messages)

    # Try to extract the JSON plan from the LLM response
    try:
        # The LLM response is a string (or sometimes a list, depending on LLM)
        content = response.content
        if isinstance(content, list):
            content = "\n".join(str(x) for x in content)
        # Find the first JSON list in the response
        start = content.find('[')
        end = content.rfind(']') + 1
        plan_json = content[start:end]
        plan = json.loads(plan_json)
    except Exception as e:
        # If extraction fails, return an empty plan
        plan = []
    # Return the parsed plan (list of cleaning tasks)
    return plan 