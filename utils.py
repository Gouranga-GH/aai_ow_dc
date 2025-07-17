import pandas as pd

# Function to profile a DataFrame: missing values, data types, unique values
# Returns a summary dictionary for LLM input

def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    Profiles the DataFrame to summarize missing values, data types, and unique values for each column.
    This summary is used as input for the LLM orchestrator to plan cleaning steps.
    """
    profile = {}
    # Loop through each column and collect stats
    for col in df.columns:
        profile[col] = {
            'dtype': str(df[col].dtype),  # Data type of the column
            'num_missing': int(df[col].isnull().sum()),  # Number of missing values
            'num_unique': int(df[col].nunique()),  # Number of unique values
            'sample_values': df[col].dropna().unique()[:5].tolist()  # Up to 5 unique non-null values
        }
    return profile

# Function to sample the first n rows of the DataFrame for fast LLM processing

def sample_dataframe(df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    """
    Returns the first n rows from the DataFrame for faster LLM processing.
    If the DataFrame has fewer than n rows, returns the whole DataFrame.
    This ensures that the data shown in the cleaning analysis matches the preview.
    """
    return df.head(n).copy() 