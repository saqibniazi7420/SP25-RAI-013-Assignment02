"""
Dataset loader for the Twitter US Airline Sentiment dataset (14,640 tweets).
Checks local paths first and downloads from public mirrors if not already cached.
"""

from pathlib import Path
import pandas as pd
import requests

DATA_URLS = [
    "https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment/resolve/main/Tweets.csv",
    "https://raw.githubusercontent.com/kolaveridi/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
]


def load_airline_dataset(data_path: str = "data/Tweets.csv") -> pd.DataFrame:
    """Load Tweets.csv, downloading it into `data/` if not present locally."""
    path = Path(data_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        last_error = None
        for url in DATA_URLS:
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                path.write_bytes(resp.content)
                break
            except Exception as exc:
                last_error = exc
        if not path.exists():
            raise RuntimeError(
                f"Could not download Twitter US Airline Sentiment dataset: {last_error}. "
                "Please download Tweets.csv from Kaggle (crowdflower/twitter-airline-sentiment) "
                f"and place it at {path.resolve()}."
            )

    df = pd.read_csv(path)
    required_cols = {"text", "airline_sentiment"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Expected columns {required_cols}, found {set(df.columns)}")

    df = df[["tweet_id", "airline_sentiment", "airline", "text"]].copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["airline_sentiment"] = df["airline_sentiment"].str.lower().str.strip()
    return df
