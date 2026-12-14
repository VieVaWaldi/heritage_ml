from pathlib import Path
import re
import xml.etree.ElementTree as ET
from typing import List, Tuple
import pandas as pd

HERE = Path(__file__).parent


def load_cindy_data(file_path: Path = HERE / "data/cindy_abstracts.xml") -> List[Tuple[str, str, int]]:
    tree = ET.parse(file_path)
    root = tree.getroot()

    results: List[Tuple[str, str, int]] = []

    for record in root.findall('.//record'):
        title_ele = record.find('.//titles/title/style')
        title = sanitize_text(title_ele.text) if title_ele is not None and title_ele.text else ""

        abstract_ele = record.find('.//abstract/style')
        abstract = sanitize_text(abstract_ele.text) if abstract_ele is not None and abstract_ele.text else ""

        if title and abstract:
            results.append((title, abstract, 1))

    return results


def load_negative_data(file_path: Path = HERE / "data/bert_classified_not_ch_subset.csv") -> List[Tuple[str, str, int]]:
    df = pd.read_csv(file_path)

    results: List[Tuple[str, str, int]] = []

    for _, row in df.iterrows():
        title = sanitize_text(str(row['title'])) if pd.notna(row['title']) else ""
        abstract = sanitize_text(str(row['abstract'])) if pd.notna(row['abstract']) else ""

        if title and abstract:
            results.append((title, abstract, 0))

    return results


def load_all_data(
        positive_path: Path = HERE / "data/cindy_abstracts.xml",
        negative_path: Path = HERE / "data/bert_classified_not_ch_subset.csv"
) -> Tuple[List[str], List[int]]:
    """Load both positive and negative data, returning texts and labels separately."""
    positive_data = load_cindy_data(positive_path)
    negative_data = load_negative_data(negative_path)

    all_data = positive_data + negative_data

    texts = [f"{title}: {abstract}" for title, abstract, _ in all_data]
    labels = [label for _, _, label in all_data]

    return texts, labels


def sanitize_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")
    text = text.replace('\x00', '')

    return text


if __name__ == "__main__":
    texts, labels = load_all_data()

    print(f"Total records: {len(texts)}")
    print(f"Positive (CH): {sum(labels)}")
    print(f"Negative (not CH): {len(labels) - sum(labels)}")