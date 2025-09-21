import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
import logging
import os

logging.basicConfig(level=logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_model():
    try:
        logger.info('Starting Model training : ')
        train_df = pd.read_csv("data/raw/train.csv")

        X_train = train_df.drop('MedHouseVal',axis = 1)
        y_train = train_df['MedHouseVal']

        model = RandomForestRegressor(n_estimators=100,random_state=42)
        model.fit(X_train,y_train)

        os.makedirs("models",exist_ok=True)
        joblib.dump(model,'models/random_forest_regressor.joblib')

        logger.info("Model training successful. Model saved in models/.")

    except Exception as e:
        logger.error(f"Error during Model training : {e}")
        raise

    if __name__ == '__main__':
        train_model()
        