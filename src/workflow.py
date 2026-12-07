from prefect import flow, task
from src.train import run_training

@task
def train_and_track():
    return run_training()

@flow(name="traffic-congestion-pipeline")
def traffic_pipeline():
    train_and_track()

if __name__ == "__main__":
    traffic_pipeline()
