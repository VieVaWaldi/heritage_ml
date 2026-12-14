from pathlib import Path
import numpy as np
import time
import pandas as pd
from tqdm import tqdm
from transformers import pipeline

HERE = Path(__file__).parent

classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")

df = pd.read_csv(HERE / "data/maybe_not_ch.csv")
df = df.replace({np.nan: None})


def classify_row(row):
    user_prompt = f'Paper title: {row["title"]}, abstract: {row["abstract"]}'

    result = classifier(user_prompt,
                        candidate_labels=["is cultural heritage research",
                                          "is not cultural heritage research"])

    top_label = result['labels'][0]
    top_score = result['scores'][0]

    label_map = {
        "is cultural heritage research": "yes",
        "is not cultural heritage research": "no"
    }

    return label_map[top_label], top_score

start = time.time()
tqdm.pandas(desc="Classifying abstracts")
df[['prediction', 'confidence_abstract']] = df.apply(
    lambda row: pd.Series(classify_row(row)), axis=1
)
df.to_csv(HERE / "data/maybe_not_ch_classified.csv", index=False)
print("took", time.time() - start)

df = pd.read_csv(HERE / "data/maybe_not_ch_classified.csv")
df[df['prediction'] == 'no'][['title', 'abstract', 'confidence_abstract']].to_csv(HERE / "data/not_ch_subset.csv", index=False)