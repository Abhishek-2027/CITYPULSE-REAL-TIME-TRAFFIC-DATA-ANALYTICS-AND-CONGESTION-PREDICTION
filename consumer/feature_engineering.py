"""
CityPulse - Feature Engineering
================================
Assembles ML feature vectors from preprocessed traffic data.

Paper Section 3.3 - Model Features:
  - v_Vel         : Vehicle velocity (most important, >50% importance)
  - v_Acc         : Vehicle acceleration
  - Space_Headway : Distance to vehicle ahead
  - Time_Headway  : Time gap to vehicle ahead
"""

import logging
from pyspark.sql import DataFrame
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline

logger = logging.getLogger("CityPulse.FeatureEngineering")

# Exact feature order as per paper - DO NOT change order (affects model consistency)
ML_FEATURE_COLS = ["v_Vel", "v_Acc", "Space_Headway", "Time_Headway"]


def assemble_features(df: DataFrame, output_col: str = "features") -> DataFrame:
    """
    Assemble raw columns into a dense feature vector for ML.

    Args:
        df: Preprocessed Spark DataFrame
        output_col: Name for the assembled features column

    Returns:
        DataFrame with added 'features' column
    """
    logger.info(f"Assembling feature vector from: {ML_FEATURE_COLS}")

    assembler = VectorAssembler(
        inputCols=ML_FEATURE_COLS,
        outputCol=output_col,
        handleInvalid="skip"    # Skip rows with remaining invalid values
    )

    result = assembler.transform(df)
    logger.info(f"Feature assembly complete. Output column: '{output_col}'")
    return result


def assemble_and_scale_features(df: DataFrame) -> tuple:
    """
    Assemble features and apply StandardScaler for KMeans clustering.
    KMeans benefits from scaled features.

    Returns:
        (transformed_df, scaler_model) tuple
    """
    logger.info("Assembling and scaling features for KMeans...")

    assembler = VectorAssembler(
        inputCols=ML_FEATURE_COLS,
        outputCol="raw_features",
        handleInvalid="skip"
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True
    )

    pipeline = Pipeline(stages=[assembler, scaler])
    model    = pipeline.fit(df)
    result   = model.transform(df)

    logger.info("Feature scaling complete.")
    return result, model
