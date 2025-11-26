import os
from google.cloud import bigquery
from google.api_core.exceptions import NotFound, Forbidden

PROJECT_ID = os.getenv("PROJECT_ID", "ai-lab-479202")
DATASET_ID = f"{PROJECT_ID}.vision_game"
TABLE_ID = f"{DATASET_ID}.punch_events"

def setup_bq():
    client = bigquery.Client(project=PROJECT_ID)

    # 1. Check/Create Dataset
    try:
        client.get_dataset(DATASET_ID)
        print(f"Dataset {DATASET_ID} already exists.")
    except NotFound:
        print(f"Dataset {DATASET_ID} not found. Creating...")
        dataset = bigquery.Dataset(DATASET_ID)
        dataset.location = "asia-southeast1" # Matching the region note in punch_game.py
        try:
            dataset = client.create_dataset(dataset, timeout=30)
            print(f"Created dataset {dataset.dataset_id}")
        except Forbidden as e:
            print(f"Error creating dataset: {e}")
            return
    except Forbidden as e:
        print(f"Access Denied accessing dataset: {e}")
        return

    # 2. Check/Create Table
    schema = [
        bigquery.SchemaField("event_ts", "TIMESTAMP"),
        bigquery.SchemaField("user_id", "STRING"),
        bigquery.SchemaField("hand", "STRING"),
        bigquery.SchemaField("hand_state", "STRING"),
        bigquery.SchemaField("hit", "BOOLEAN"),
        bigquery.SchemaField("object_id", "STRING"),
        bigquery.SchemaField("frame_no", "INTEGER"),
        bigquery.SchemaField("conf_score", "FLOAT"),
        bigquery.SchemaField("x", "FLOAT"),
        bigquery.SchemaField("y", "FLOAT"),
    ]

    try:
        client.get_table(TABLE_ID)
        print(f"Table {TABLE_ID} already exists.")
    except NotFound:
        print(f"Table {TABLE_ID} not found. Creating...")
        table = bigquery.Table(TABLE_ID, schema=schema)
        try:
            table = client.create_table(table)
            print(f"Created table {table.table_id}")
        except Forbidden as e:
            print(f"Error creating table: {e}")
            return
    except Forbidden as e:
        print(f"Access Denied accessing table: {e}")
        return

if __name__ == "__main__":
    setup_bq()
