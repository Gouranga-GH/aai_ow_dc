import pandas as pd

# Synthesizer function: merges cleaned columns into the original DataFrame

def synthesize_cleaned_data(original_df: pd.DataFrame, cleaned_columns: dict) -> pd.DataFrame:
    """
    Given the original DataFrame and a dict of cleaned columns (column name -> Series),
    replace the relevant columns in the DataFrame with the cleaned versions.
    Returns the cleaned DataFrame.
    """
    # Make a copy of the original DataFrame to avoid modifying it in place
    df = original_df.copy()
    # Replace each column in the DataFrame with its cleaned version
    for col, cleaned_col in cleaned_columns.items():
        if col in df.columns and isinstance(cleaned_col, pd.Series):
            df[col] = cleaned_col
    # Return the fully cleaned DataFrame
    return df 