"""
CityPulse - Warehouse Analytical Queries
==========================================
SQL-style queries on the HDFS warehouse for data analysis
and visualization (matching paper Figure 2 and Figure 3).
"""

import logging
import pandas as pd

logger = logging.getLogger("CityPulse.Queries")


def avg_velocity_by_lane(df) -> pd.DataFrame:
    """Figure 2 Left: Average velocity across lanes."""
    return (df.groupBy("Lane_ID")
              .agg({"v_Vel": "avg"})
              .withColumnRenamed("avg(v_Vel)", "avg_velocity")
              .orderBy("Lane_ID")
              .toPandas())


def congestion_distribution(df) -> pd.DataFrame:
    """Figure 2 Right: Distribution of congestion levels."""
    return (df.groupBy("congestion_label")
              .count()
              .orderBy("congestion_label")
              .toPandas())


def vehicle_count_by_lane(df) -> pd.DataFrame:
    """Figure 3 Left: Vehicle count per lane."""
    return (df.groupBy("Lane_ID")
              .count()
              .withColumnRenamed("count", "vehicle_count")
              .orderBy("Lane_ID")
              .toPandas())


def avg_space_headway_by_lane(df) -> pd.DataFrame:
    """Figure 3 Right: Average space headway by lane."""
    return (df.groupBy("Lane_ID")
              .agg({"Space_Headway": "avg"})
              .withColumnRenamed("avg(Space_Headway)", "avg_space_headway")
              .orderBy("Lane_ID")
              .toPandas())
