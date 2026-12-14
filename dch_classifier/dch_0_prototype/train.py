from pathlib import Path
import datetime
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import BertForSequenceClassification

from dch_classifier.dch_0_prototype.load_data import load_all_data
from common.torch_utils.Dataset import TextDataset

HERE = Path(__file__).parent

torch.cuda.empty_cache()
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

"""
Following this: https://www.kaggle.com/code/mexwell/bert-for-binary-classification#Table-of-Content
* Model gets downloaded here: ~/.cache/huggingface
* Model information https://huggingface.co/google-bert/bert-base-uncased
"""

BATCH_SIZE = 16
EPOCHS = 2
SEED = 42
torch.manual_seed(SEED)

""" Data Prep """

texts, labels = load_all_data()

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.15, random_state=SEED, stratify=labels
)

train_data = TextDataset(train_texts, train_labels)
test_data = TextDataset(test_texts, test_labels)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=len(test_data))

print(f"Train: {len(train_texts)} (pos: {sum(train_labels)}, neg: {len(train_labels) - sum(train_labels)})")
print(f"Test: {len(test_texts)} (pos: {sum(test_labels)}, neg: {len(test_labels) - sum(test_labels)})")

""" Model """

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2,
    output_attentions=False,
    output_hidden_states=False)
model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8)

""" Training Loop """

training_stats = []
epoch_loss_train = []
total_t0 = time.time()

for epoch in range(1, EPOCHS + 1):
    start = time.time()
    model.train()
    t0 = time.time()
    print("")
    print("================ Epoch {:} / {:} ================".format(epoch, EPOCHS))
    train_all_predictions = []
    train_all_true_labels = []
    for step, data in enumerate(train_loader):
        if step % 40 == 0 and not step == 0:
            elapsed = int(round(time.time() - t0))
            elapsed = str(datetime.timedelta(seconds=elapsed))
            print(
                "  Batch {:>5,}  of  {:>5,}.    Elapsed: {:}.".format(
                    step, len(train_loader), elapsed
                )
            )

        targets = data["targets"].to(device)
        mask = data["attention_mask"].to(device)
        ids = data["input_ids"].to(device)

        model.zero_grad()

        loss, logits = model(
            ids, token_type_ids=None, attention_mask=mask, labels=targets
        ).to_tuple()
        epoch_loss_train.append(loss.item())

        cpu_logits = logits.cpu().detach().numpy()
        train_all_predictions.extend(np.argmax(cpu_logits, axis=1).flatten())
        train_all_true_labels.extend(targets.cpu().numpy())

        loss.backward()
        optimizer.step()
    train_accuracy = accuracy_score(train_all_true_labels, train_all_predictions)
    train_precision, train_recall, train_f1, _ = precision_recall_fscore_support(
        train_all_true_labels, train_all_predictions, average="binary"
    )
    print("")
    print('---TRAIN METRICS---')
    print(f"Loss: {np.mean(epoch_loss_train):.4f}")
    print(f"Accuracy: {train_accuracy:.4f}")
    print(f"Precision: {train_precision:.4f}")
    print(f"Recall: {train_recall:.4f}")
    print(f"F1-Score: {train_f1:.4f}")
    print("")

    # VALIDATION
    print("Running validation ...")
    print("")
    model.eval()
    epoch_loss_test = []
    test_all_predictions = []
    test_all_true_labels = []
    for data in test_loader:
        targets = data["targets"].to(device)
        mask = data["attention_mask"].to(device)
        ids = data["input_ids"].to(device)

        with torch.no_grad():
            loss, logits = model(ids, token_type_ids=None, attention_mask=mask, labels=targets).to_tuple()

        epoch_loss_test.append(loss.item())
        cpu_logits = logits.cpu().detach().numpy()
        test_all_predictions.extend(np.argmax(cpu_logits, axis=1).flatten())
        test_all_true_labels.extend(targets.cpu().numpy())
    test_accuracy = accuracy_score(test_all_true_labels, test_all_predictions)
    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
        test_all_true_labels, test_all_predictions, average="binary"
    )
    print("")
    print('---TEST METRICS---')
    print(f"Loss: {np.mean(epoch_loss_test):.4f}")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    print(f"F1-Score: {test_f1:.4f}")

    training_stats.append(
        {
            'epoch': epoch,
            'Training Loss': np.mean(epoch_loss_train),
            'Training Accuracy': train_accuracy,
            'Training Precision': train_precision,
            'Training Recall': train_recall,
            'Training F1': train_f1,
            'Validation Loss': np.mean(epoch_loss_test),
            'Validation Accuracy': test_accuracy,
            'Validation Precision': test_precision,
            'Validation Recall': test_recall,
            'Validation F1': test_f1
        }
    )

    print(f"Epoch took {round(time.time() - start, 2)} seconds")

df_statistics = pd.DataFrame(data=training_stats)
df_statistics = df_statistics.set_index('epoch')
print(df_statistics)

""" Save Model and Results """

model_save_path = HERE / 'models/bert_classifier'
model.save_pretrained(model_save_path)
print(f"\nModel saved to {model_save_path}")

results = {
    'model_info': {
        'model_name': 'bert-base-uncased',
        'num_labels': 2,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'seed': SEED,
        'device': device,
        'training_date': datetime.datetime.now().isoformat()
    },
    'dataset_info': {
        'train_size': len(train_texts),
        'test_size': len(test_texts),
        'train_positive': int(sum(train_labels)),
        'train_negative': int(len(train_labels) - sum(train_labels)),
        'test_positive': int(sum(test_labels)),
        'test_negative': int(len(test_labels) - sum(test_labels))
    },
    'training_stats': training_stats
}

results_path = HERE / 'models/training_results.json'
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"Training results saved to {results_path}")

print(f"\nTotal training time: {round(time.time() - total_t0, 2)} seconds")