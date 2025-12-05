import os
import torch
import torch.nn as nn
from safetensors.torch import load_file
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download

app = Flask(__name__)

class AttentionPooler(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, last_hidden_state, attention_mask):
        attention_scores = self.attention(last_hidden_state)
        mask = attention_mask.unsqueeze(-1)
        attention_scores[mask == 0] = -1e4
        attention_weights = torch.softmax(attention_scores, dim=1)
        pooled_output = torch.sum(last_hidden_state * attention_weights, dim=1)
        return pooled_output

class EssayScorer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(model)
        hidden_size = self.transformer.config.hidden_size
        self.pooler = AttentionPooler(hidden_size)
        self.regressor = nn.Linear(hidden_size, 6)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        out = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = out.last_hidden_state
        pooled = self.pooler(last_hidden_state, attention_mask)
        scores = self.regressor(pooled)

        if labels is not None:
            loss = nn.MSELoss()(scores, labels)
            return {"loss": loss, "logits": scores}
        return {"logits": scores}

model_path = "diwasluitel/AutomatedEssayScorer"
base_model = 'microsoft/deberta-v3-base'

def load_model():
    global tokenizer, model
    try:
        print(f"Loading model: {model_path}...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = EssayScorer(model=base_model)
        model_weights_path = model_weights_path = hf_hub_download(repo_id=model_path, filename="model.safetensors")
        state_dict = load_file(model_weights_path)
        model.load_state_dict(state_dict)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model (Demo Mode Active): {e}")
        tokenizer = None
        model = None

load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    essay = data.get('essay', '')

    if not essay:
        return jsonify({'error': 'Please enter an essay.'}), 400

    output_labels = ['Cohesion', 'Syntax', 'Vocabulary', 'Phraseology', 'Grammar', 'Conventions']
    
    if model and tokenizer:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model.eval()

            inputs = tokenizer(essay, return_tensors='pt', truncation=True, padding=False, max_length=1024)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

            scores = outputs['logits'].cpu().numpy()[0]
            results = dict(zip(output_labels, scores))
            
        except Exception as e:
            return jsonify({'error': f"Prediction failed: {str(e)}"}), 500
    else:
        import random
        results = {label: round(random.uniform(1.0, 5.0), 2) for label in output_labels}

    formatted_results = {}
    for label, score in results.items():
        formatted_results[label] = f"{score:.1f}"

    return jsonify(formatted_results)

if __name__ == '__main__':
    app.run(debug=True)