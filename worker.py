import os
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
import pandas as pd
import traceback
import numpy as np
import category_encoders as ce
from sklearn import preprocessing

# Worker function: uses LLM to generate and execute cleaning code for a column

def clean_column_with_llm(task: dict, column: pd.Series, groq_api_key: str, model: str = "llama3-8b-8192") -> tuple:
    """
    Given a cleaning task and a pandas Series, use the LLM to generate Python code to perform the cleaning.
    Executes the code and returns a tuple:
    (cleaned_column, code, error, before_values, after_values)
    - cleaned_column: the cleaned Series (or original if failed)
    - code: the generated code (string)
    - error: error message if any, else None
    - before_values: first 10 values before cleaning
    - after_values: first 10 values after cleaning
    """
    # Set up the LLM API key and model
    os.environ["GROQ_API_KEY"] = groq_api_key
    llm = ChatGroq(model=model)

    # Prepare the prompt for the LLM
    # The prompt is very explicit to avoid common LLM mistakes and hallucinations
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(
            content="""
You are a Python data cleaning assistant. Given a pandas Series and a cleaning task, generate Python code to perform the cleaning.
The code should define a function `clean_column(col)` that takes a pandas Series and returns the cleaned Series.
IMPORTANT:
- Output ONLY the code for the function, and nothing else. Do NOT include any markdown, comments, or explanations.
- The function MUST use a return statement to return the cleaned Series. Do NOT use inplace=True. Always return the result of the operation.
- Do NOT use col.cat.fillna. Use col.fillna directly, or convert to string/object before filling.
- The cleaned Series must have the same length and index as the input. If removing outliers, cap values using where(..., ...) instead of dropping rows.
- If filling missing values in a categorical column, convert to string/object type before filling with a new value.
- If using LabelEncoder, always return a pandas Series with the same index as the input.
- The following libraries are already installed and available for use: pandas (as pd), numpy (as np), scikit-learn (as sklearn, and preprocessing), and category_encoders (as ce).
- You may import and use these libraries as needed for data cleaning.
- The output Series must have the same length and index as the input.
Examples:
# Fill missing values in a numeric column:
def clean_column(col):
    return col.fillna(col.median())
# Fill missing values in a categorical column:
def clean_column(col):
    return col.astype(str).fillna('C')
# Encode with LabelEncoder:
def clean_column(col):
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    col = col.astype(str).fillna('Unknown')
    return pd.Series(le.fit_transform(col), index=col.index)
# Cap outliers at 99th percentile:
def clean_column(col):
    return col.where(col <= col.quantile(0.99), col.quantile(0.99))
"""
        ),
        HumanMessage(
            content=(
                f"Task: {task['operation']} on column '{task['column']}'. Details: {task.get('details','')}\n"
                f"Here are the first 10 values of the column:\n{column.head(10).to_list()}\n"
                f"The dtype is: {column.dtype}"
            )
        )
    ])

    # Render the prompt to a list of messages for the LLM
    messages = prompt.format_messages()
    # Call the LLM to generate the cleaning function code
    response = llm.invoke(messages)
    raw_code = response.content
    if isinstance(raw_code, list):
        raw_code = "\n".join(str(x) for x in raw_code)

    # Extract code block between triple backticks if present, else function definition
    # This avoids executing markdown or explanations
    code_block = re.search(r'```(?:python)?\s*([\s\S]+?)```', raw_code)
    if code_block:
        code = code_block.group(1)
    else:
        match = re.search(r'def clean_column\(col\):[\s\S]+', raw_code)
        code = match.group(0) if match else raw_code

    # Post-processing: If no 'return' in code, try to auto-insert for one-liners
    if 'return' not in code:
        lines = code.split('\n')
        if len(lines) == 1 and ':' in lines[0]:
            # e.g., def clean_column(col): col.fillna(col.mean())
            header, expr = lines[0].split(':', 1)
            code = f"{header}:\n    return{expr if expr.strip().startswith('return') else ' ' + expr.strip()}"

    # Post-processing: If code uses fillna without return, auto-insert return
    if 'fillna' in code and 'return' not in code:
        code = re.sub(r'(def clean_column\(col\):)(.*fillna\(.*\))', r'\1\n    return\2', code)

    # Post-processing: If code uses LabelEncoder, ensure output is a Series with same index
    if 'LabelEncoder' in code and 'pd.Series' not in code:
        code = code.replace('return le.fit_transform(col)', 'return pd.Series(le.fit_transform(col), index=col.index)')

    # Post-processing: If code uses col.cat.fillna, replace with col.astype(str).fillna(...)
    code = re.sub(r'col\.cat\.fillna\(([^)]+)\)', r'col.astype(str).fillna(\1)', code)

    # Post-processing: If code returns a filtered Series (e.g., col[col <= ...]), replace with capping
    code = re.sub(r'return col\[col <= (col\.quantile\(0\.99\))\]', r'return col.where(col <= \1, \1)', code)

    error = None
    cleaned = column
    before_values = column.head(10).to_list()
    after_values = before_values

    # Try to execute the generated code safely
    try:
        local_vars = {}
        # Provide popular libraries in the global scope for exec
        global_vars = {'pd': pd, 'np': np, 'ce': ce, 'preprocessing': preprocessing, 'sklearn': preprocessing}
        exec(code, global_vars, local_vars)
        clean_func = local_vars['clean_column']
        result = clean_func(column)
        # If result is a numpy array, convert to pandas Series with same index
        if isinstance(result, np.ndarray):
            result = pd.Series(result, index=column.index)
        # Validation: must be Series, same length, not all NaN/zeros, and not identical to input
        valid = (
            isinstance(result, pd.Series) and
            len(result) == len(column) and
            not (result.isna().all() or (result == 0).all()) and
            not result.equals(column)
        )
        if valid:
            cleaned = result
            after_values = cleaned.head(10).to_list()
        else:
            error = "LLM cleaning output invalid or unchanged. Using original column.\nRaw LLM output:\n" + raw_code
            after_values = column.head(10).to_list()
    except Exception as e:
        # If code execution fails, capture the error and show the raw LLM output for debugging
        error = f"Error executing LLM code: {e}\nRaw LLM output:\n{raw_code}\n{traceback.format_exc()}"
        after_values = column.head(10).to_list()
    # Return the cleaned column, the code, any error, and before/after values for UI display
    return cleaned, code, error, before_values, after_values 