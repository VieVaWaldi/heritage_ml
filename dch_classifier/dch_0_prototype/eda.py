""" EDA """

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from dch_classifier.dch_0_prototype.load_data import load_all_data

texts, labels = load_all_data()

word_cnt = [len(r.split()) for r in texts]
sns.displot(word_cnt, )
plt.title("Word Count Distribution")
plt.show()

label_counts = pd.Series(labels).value_counts()
print(f"Label distribution:\n{label_counts}")

sns.barplot(x=label_counts.index, y=label_counts.values)
plt.title("Label Distribution (0=Not CH, 1=CH)")
plt.show()
