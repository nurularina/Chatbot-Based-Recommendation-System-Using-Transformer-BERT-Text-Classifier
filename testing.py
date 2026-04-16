
import torch
import torch.nn as nn
import json

from train_BERTmodel import tokenizer, model, device, tags

# Testing function
def test_model(model, test_texts, test_labels, tokenizer, device):
    model.eval()
    correct = 0
    total = len(test_texts)
    
    with torch.no_grad():
        for text, label in zip(test_texts, test_labels):
            encoding = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            predicted_class = torch.argmax(outputs.logits, dim=-1).item()
            if predicted_class == label:
                correct += 1
    
    accuracy = 100 * correct / total
    print(f"Testing Accuracy: {accuracy:.2f}%")
    return accuracy

# Load test data
with open("test_data.json", "r") as f:
    test_data = json.load(f)

test_texts = test_data["texts"]
test_labels = test_data["labels"]
test_model(model, test_texts, test_labels, tokenizer, device)

# Prediction function
def predict(text):
    model.eval()
    encoding = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(probs, dim=-1).item()
    
    return tags[predicted_class]

# Example prediction
print(predict("See you later"))
