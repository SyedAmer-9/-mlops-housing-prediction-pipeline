import os
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(levelname)s - %(message)s')

def run_data_ingestation():
    try:
        logging.info("Starting data ingestation...")
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame 

        os.makedirs('data/raw',exist_ok=True)

        train_df,test_df = train_test_split(df,test_size=0.2,random_state=42)

        train_df.to_csv('data/raw/train.csv',index=False)
        test_df.to_csv('data/raw/test.csv',index=False)

        logging.info("Data ingestion completed succesfully.Train and test sets saved")
    except Exception as e:
        logging.error(f"Error during data ingestion: {e}")
        raise
if __name__ == '__main__':
    run_data_ingestation()

