import json
import torch
import random
from transformers import DistilBertTokenizer, BertForSequenceClassification
from get_recommendation import recommend_books_by_genre, recommend_books_by_title

# Load intents
with open('intents.json', 'r') as json_data:
    intents = json.load(json_data)

# Load tokenizer and model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=len(intents["intents"])).to(device)
model.load_state_dict(torch.load("distilbert_chatbot.pth"))
model.eval()

bot_name = "bot"
print("Let's chat! (type 'quit' to exit)")

while True:
    sentence = input("You: ")
    if sentence.lower() == "quit":
        break

    # Tokenize input
    encoding = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(probs, dim=-1).item()
    tag = intents["intents"][predicted_class]["tag"]

    # Check probability threshold
    if probs[0][predicted_class].item() > 0.75:
        if tag == "recommendation":  # Jika intent cocok dengan rekomendasi
            recommendation_response = recommend_books_by_genre(sentence)
            print(f"{bot_name}: {random.choice(intents['intents'][predicted_class]['responses'])}")
            print(f"{recommendation_response}")
            if tag == "recommendation":
                recommendation_response = recommend_books_by_title(sentence)
                print(f"{recommendation_response}")
        else:
            print(f"{bot_name}: {random.choice(intents['intents'][predicted_class]['responses'])}")
    else:
        print(f"{bot_name}: Please, give me some spesific information dear!!")
