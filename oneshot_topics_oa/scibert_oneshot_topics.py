from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import pipeline

HERE = Path(__file__).parent

classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")

df = pd.read_csv(HERE / "data/openalex_topic_mapping.csv")
df = df.replace({np.nan: None})


def classify_row(row):
    user_prompt = (f'Topic name: {row["topic_name"]}, subfield name: {row["subfield_name"]}, '
                   f'field name: {row["field_name"]}. Keywords: {row["keywords"]}. '
                   f'Summary: {row["summary"]}.')

    result = classifier(user_prompt,
                        candidate_labels=["is cultural heritage research",
                                          "might be cultural heritage research",
                                          "is not cultural heritage research"])

    top_label = result['labels'][0]
    top_score = result['scores'][0]

    label_map = {
        "is cultural heritage research": "yes",
        "might be cultural heritage research": "maybe",
        "is not cultural heritage research": "no"
    }

    return label_map[top_label], top_score


tqdm.pandas(desc="Classifying topics")
df[['prediction', 'confidence']] = df.apply(
    lambda row: pd.Series(classify_row(row)), axis=1
)
df.to_csv(HERE / "data/openalex_topics_classified.csv", index=False)
