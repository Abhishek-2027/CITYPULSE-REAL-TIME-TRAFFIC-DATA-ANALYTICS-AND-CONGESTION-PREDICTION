"""
CityPulse - HDFS Data Warehouse Loader
========================================
Manages reading and writing traffic data to HDFS.
Uses PySpark for distributed I/O.

Paper Section 3.2:
  'Temporary results are stored locally before being written to the main data warehouse.'
  'Processed results are saved to CSV and stored in the warehouse,
   later used for ML training and predictions.'
"""

import os
import sys
import logging

from pyspark.sql import SparkSession, DataFrame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("CityPulse.Warehouse")

HDFS_BASE      = os.getenv("HDFS_BASE", "hdfs://localhost:9000/citypulse")
WAREHOUSE_PATH = f"{HDFS_BASE}/warehouse"
TEMP_PATH      = f"{HDFS_BASE}/temp"


def get_spark() -> SparkSession:
    return (SparkSession.builder
            .appName("CityPulse-Warehouse")
            .master("yarn")
            .config("spark.hadoop.fs.defaultFS", "hdfs://localhost:9000")
            .getOrCreate())


def write_to_warehouse(df: DataFrame, table_name: str, mode: str = "append") -> None:
    """
    Write a Spark DataFrame to the HDFS warehouse as Parquet.
    Parquet is more efficient than CSV for large datasets.

    Args:
        df:         Spark DataFrame to write
        table_name: Subdirectory in warehouse (e.g., 'traffic_processed')
        mode:       'append' or 'overwrite'
    """
    path = f"{WAREHOUSE_PATH}/{table_name}"
    logger.info(f"Writing to HDFS warehouse: {path} (mode={mode})")

    (df.write
     .mode(mode)
     .option("compression", "snappy")
     .parquet(path))

    logger.info(f"Write complete: {path}")


def write_temp(df: DataFrame, batch_id: int) -> None:
    """
    Write batch to temp storage before warehouse persistence.
    Implements the temporary data storage layer from the paper.
    """
    path = f"{TEMP_PATH}/batch_{batch_id}"
    logger.debug(f"Writing temp batch {batch_id} to {path}")

    (df.coalesce(1)
     .write
     .mode("overwrite")
     .option("header", "true")
     .csv(path))


def read_from_warehouse(table_name: str) -> DataFrame:
    """
    Read a table from the HDFS warehouse.
    """
    spark = get_spark()
    path  = f"{WAREHOUSE_PATH}/{table_name}"
    logger.info(f"Reading from warehouse: {path}")
    return spark.read.parquet(path)


def read_csv_to_hdfs(local_csv: str, hdfs_path: str) -> None:
    """
    Upload a local CSV file to HDFS.
    Used to load the initial dataset into HDFS.
    """
    spark = get_spark()
    logger.info(f"Loading {local_csv} → {hdfs_path}")

    df = spark.read.option("header", "true").option("inferSchema", "true").csv(local_csv)
    logger.info(f"  Rows: {df.count():,}")

    (df.write
     .mode("overwrite")
     .option("compression", "snappy")
     .parquet(hdfs_path))

    logger.info(f"Upload complete: {hdfs_path}")


def get_warehouse_stats() -> dict:
    """
    Return basic statistics about the warehouse.
    """
    spark = get_spark()
    stats = {}

    try:
        df            = read_from_warehouse("traffic_processed")
        stats["rows"] = df.count()
        stats["schema"] = str(df.schema)
        label_dist    = (df.groupBy("congestion_label")
                         .count()
                         .orderBy("congestion_label")
                         .collect())
        stats["label_distribution"] = {row["congestion_label"]: row["count"]
                                        for row in label_dist}
        logger.info(f"Warehouse stats: {stats}")
    except Exception as e:
        logger.warning(f"Could not read warehouse stats: {e}")
        stats["error"] = str(e)

    return stats
