"""
Merge sales and store datasets on the Store column.
"""

import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
from utils.config import MERGED_CSV, INTERIM_DIR
from ingestion.load_sales_data import load_sales_data
from ingestion.load_store_data import load_store_data

logger = get_logger("ingestion.merge_datasets")


def merge_datasets(
    sales_df: pd.DataFrame = None,
    store_df: pd.DataFrame = None,
    output_path: str = MERGED_CSV,
) -> pd.DataFrame:
    """Merge sales and store DataFrames on 'Store' and save to CSV.

    Parameters
    ----------
    sales_df : pd.DataFrame, optional
        Pre-loaded sales DataFrame. Loaded from CSV if None.
    store_df : pd.DataFrame, optional
        Pre-loaded store DataFrame. Loaded from CSV if None.
    output_path : str
        Destination path for the merged CSV.

    Returns
    -------
    pd.DataFrame
        The merged DataFrame.
    """
    if sales_df is None:
        sales_df = load_sales_data()
    if store_df is None:
        store_df = load_store_data()

    logger.info(
        "Merging datasets — sales: %d rows, store: %d rows",
        len(sales_df),
        len(store_df),
    )

    merged_df = pd.merge(sales_df, store_df, on="Store", how="left")

    logger.info(
        "Merge complete — %d rows, %d columns", len(merged_df), len(merged_df.columns)
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    merged_df.to_csv(output_path, index=False)
    logger.info("Merged dataset saved to %s", output_path)

    return merged_df


if __name__ == "__main__":
    df = merge_datasets()
    print(df.head())
    print(df.shape)
