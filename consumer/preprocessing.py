"""
CityPulse - Data Preprocessing
===============================
Applies all cleaning rules described in paper Section 3.2.

Preprocessing rules:
  - Fill missing velocity (v_Vel) and acceleration (v_Acc) with 0.0
  - Replace missing IDs (Lane_ID, Section_ID) with -1
  - Default gaps (Space_Headway, Time_Headway) to 0.0
"""

import logging
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType

logger = logging.getLogger("CityPulse.Preprocessing")


def preprocess(df: DataFrame) -> DataFrame:
    """
    Apply all preprocessing transformations from paper Section 3.2.

    Args:
        df: Raw Spark DataFrame with traffic columns

    Returns:
        Cleaned DataFrame ready for feature engineering
    """
    logger.info("Applying preprocessing rules from paper Section 3.2...")

    # ── 1. Fill missing velocity and acceleration with 0.0 ───────────────────
    df = df.withColumn(
        "v_Vel",
        F.when(F.col("v_Vel").isNull() | F.isnan("v_Vel"), 0.0)
         .otherwise(F.col("v_Vel").cast(FloatType()))
    )
    df = df.withColumn(
        "v_Acc",
        F.when(F.col("v_Acc").isNull() | F.isnan("v_Acc"), 0.0)
         .otherwise(F.col("v_Acc").cast(FloatType()))
    )

    # ── 2. Replace missing IDs with -1 ────────────────────────────────────────
    df = df.withColumn(
        "Lane_ID",
        F.when(F.col("Lane_ID").isNull(), -1)
         .otherwise(F.col("Lane_ID").cast(IntegerType()))
    )
    df = df.withColumn(
        "Section_ID",
        F.when(F.col("Section_ID").isNull(), -1)
         .otherwise(F.col("Section_ID").cast(IntegerType()))
    )

    # ── 3. Default headway gaps to 0.0 ────────────────────────────────────────
    df = df.withColumn(
        "Space_Headway",
        F.when(F.col("Space_Headway").isNull() | F.isnan("Space_Headway"), 0.0)
         .otherwise(F.col("Space_Headway").cast(FloatType()))
    )
    df = df.withColumn(
        "Time_Headway",
        F.when(F.col("Time_Headway").isNull() | F.isnan("Time_Headway"), 0.0)
         .otherwise(F.col("Time_Headway").cast(FloatType()))
    )

    logger.info("Preprocessing complete.")
    return df


def validate_schema(df: DataFrame) -> bool:
    """
    Check that required columns are present.
    """
    required = {"v_Vel", "v_Acc", "Space_Headway", "Time_Headway", "Lane_ID", "Section_ID"}
    present  = set(df.columns)
    missing  = required - present
    if missing:
        logger.error(f"Missing required columns: {missing}")
        return False
    return True
