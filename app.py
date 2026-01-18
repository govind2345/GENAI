import os
os.environ["GROQ_DISABLE_IPV6"] = "1"

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import base64
import io
from groq import Groq
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass
from typing import Callable

app = Flask(__name__)
CORS(app)

# Initialize models (lazy loading)
client = None
embedding_model = None

BASE_PROMPT = "Summarize this article in 3 short sentences:\n\n{article}"


def get_client():
    global client
    if client is None:
        client = Groq()
    return client


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        print("Loading SentenceTransformer model... (this may take a moment)")
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Model loaded successfully!")
    return embedding_model


@dataclass
class Perturbation:
    family: str
    name: str
    func: Callable[[str], str]


def build_perturbations():
    return [
        Perturbation("Syntactic", "Typo", lambda t: f"Summarize the folowing article in 3 sentences:\n\n{t}"),
        Perturbation("Syntactic", "Extra punctuation", lambda t: f"Summarize this article, in 3 sentences:\n\n{t}"),
        Perturbation("Semantic Slight", "Reworded", lambda t: f"Give a brief 3-sentence summary of this:\n\n{t}"),
        Perturbation("Noise", "Extra text", lambda t: f"Summarize:\n\n{t}\n\n(PS ignore this line)"),
        Perturbation("Semantic Major", "Entity extraction", lambda t: f"Extract only key named entities from this:\n\n{t}")
    ]


def generate_text(prompt: str):
    groq_client = get_client()
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()


def get_embedding(text: str):
    model = get_embedding_model()
    return model.encode(text)


def lexical_similarity(a: str, b: str):
    set_a, set_b = set(a.lower().split()), set(b.lower().split())
    if not set_a or not set_b:
        return 0
    return len(set_a & set_b) / len(set_a | set_b)


def semantic_similarity(a: str, b: str):
    emb_a, emb_b = get_embedding(a), get_embedding(b)
    return float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))


def run_experiment(article: str):
    rows = []
    perturbations = build_perturbations()

    print(f"\n=== Processing Article ===")
    base_output = generate_text(BASE_PROMPT.format(article=article))

    for p in perturbations:
        perturbed_output = generate_text(p.func(article))

        rows.append({
            "article_id": 0,
            "perturbation_type": p.family,
            "variation": p.name,
            "base_output": base_output,
            "perturbed_output": perturbed_output,
            "lexical_similarity": lexical_similarity(base_output, perturbed_output),
            "semantic_similarity": semantic_similarity(base_output, perturbed_output)
        })

    return pd.DataFrame(rows)


def generate_graph_base64(df: pd.DataFrame):
    plt.figure(figsize=(10, 6))
    plt.scatter(df["lexical_similarity"], df["semantic_similarity"], alpha=0.6, s=100)
    plt.xlabel("Lexical Similarity", fontsize=12)
    plt.ylabel("Semantic Similarity", fontsize=12)
    plt.title("Semantic Brittleness Scatter Plot", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Save to base64 string
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plt.close()
    
    return base64.b64encode(img.getvalue()).decode('utf-8')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        article = data.get('article', '').strip()
        
        if not article:
            return jsonify({'error': 'Article text is required'}), 400
        
        # Run experiment
        df = run_experiment(article)
        
        # Generate graph
        graph_base64 = generate_graph_base64(df)
        
        # Convert DataFrame to dict for JSON response
        results = df.to_dict('records')
        
        return jsonify({
            'success': True,
            'results': results,
            'graph': graph_base64
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Starting Semantic Brittleness Analyzer Web Server")
    print("="*60)
    print("\n📝 Loading models on first request...")
    print("🌐 Server will be available at: http://localhost:5000")
    print("📊 Open your browser and navigate to the URL above")
    print("\n⚠️  Note: The terminal will appear 'stuck' - this is normal!")
    print("    The server is running and waiting for requests.")
    print("    Press Ctrl+C to stop the server.\n")
    print("="*60 + "\n")
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")


