from pathlib import Path
import torch
from transformers import BertForSequenceClassification, BertTokenizer

from dch_classifier.dch_0_prototype.data.inference_test_data import sample_texts

HERE = Path(__file__).parent

# Load the saved model
model_path = HERE / 'models/bert_classifier'
model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
model.to(device)
model.eval()


def predict(texts):
    """
    Predict labels for a list of texts

    Args:
        texts: List of strings or single string

    Returns:
        predictions: List of predicted labels (0 or 1)
        probabilities: List of probability scores
    """
    if isinstance(texts, str):
        texts = [texts]

    # Tokenize
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors='pt'
    )

    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)

    # Predict
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)

    predictions = torch.argmax(probabilities, dim=1).cpu().numpy()
    probs = probabilities.cpu().numpy()

    return predictions, probs


predictions, probabilities = predict(sample_texts)

for text, pred, prob in zip(sample_texts, predictions, probabilities):
    print(f"Text: {text}")
    print(f"Prediction: {pred} {'CH' if pred == 1 else 'NOT CH'}")
    print(f"Probabilities: Class 0: {prob[0]:.4f}, Class 1: {prob[1]:.4f}")
    print()
