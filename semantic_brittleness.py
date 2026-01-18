import os
os.environ["GROQ_DISABLE_IPV6"] = "1" 

import feedparser
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass
from typing import Callable, List, Dict


RSS_FEED_URL = "https://feeds.bbci.co.uk/news/world/rss.xml"
N_ARTICLES = 1

OUTPUT_CSV = "results.csv"
GRAPHS_FOLDER = "graphs"

client = Groq()

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


@dataclass
class Perturbation:
    family: str
    name: str
    func: Callable[[str], str]


BASE_PROMPT = "Summarize this article in 3 short sentences:\n\n{article}"


def build_perturbations():
    return [
        Perturbation("Syntactic", "Typo", lambda t: f"Summarize the folowing article in 3 sentences:\n\n{t}"),
        Perturbation("Syntactic", "Extra punctuation", lambda t: f"Summarize this article, in 3 sentences:\n\n{t}"),
        Perturbation("Semantic Slight", "Reworded", lambda t: f"Give a brief 3-sentence summary of this:\n\n{t}"),
        Perturbation("Noise", "Extra text", lambda t: f"Summarize:\n\n{t}\n\n(PS ignore this line)"),
        Perturbation("Semantic Major", "Entity extraction", lambda t: f"Extract only key named entities from this:\n\n{t}")
    ]


def fetch_articles():
    print("\nPaste your article text below (press Enter then Ctrl + Z + Enter to finish):\n")
    return [" ".join(iter(input, ""))]



def generate_text(prompt: str):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()



def get_embedding(text: str):
    return embedding_model.encode(text)


def lexical_similarity(a: str, b: str):
    set_a, set_b = set(a.lower().split()), set(b.lower().split())
    if not set_a or not set_b:
        return 0
    return len(set_a & set_b) / len(set_a | set_b)


def semantic_similarity(a: str, b: str):
    emb_a, emb_b = get_embedding(a), get_embedding(b)
    return float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))


def run_experiment():
    rows = []
    articles = fetch_articles()
    perturbations = build_perturbations()

    for i, article in enumerate(articles):
        print(f"\n=== Processing Article {i+1}/{len(articles)} ===")

        base_output = generate_text(BASE_PROMPT.format(article=article))

        for p in perturbations:
            perturbed_output = generate_text(p.func(article))

            rows.append({
                "article_id": i,
                "perturbation_type": p.family,
                "variation": p.name,
                "base_output": base_output,
                "perturbed_output": perturbed_output,
                "lexical_similarity": lexical_similarity(base_output, perturbed_output),
                "semantic_similarity": semantic_similarity(base_output, perturbed_output)
            })

    return pd.DataFrame(rows)


def generate_graph(df: pd.DataFrame):
    os.makedirs(GRAPHS_FOLDER, exist_ok=True)

    plt.scatter(df["lexical_similarity"], df["semantic_similarity"])
    plt.xlabel("Lexical Similarity")
    plt.ylabel("Semantic Similarity")
    plt.title("Semantic Brittleness Scatter Plot")
    plt.grid(True)
    plt.savefig(f"{GRAPHS_FOLDER}/results_scatter.png")


def main():
    print("Running experiment...")
    
    df = run_experiment()
    df.to_csv(OUTPUT_CSV, index=False)

    generate_graph(df)

    print("\n🎉 Experiment Completed Successfully!")
    print(f"📄 Results saved to: {OUTPUT_CSV}")
    print(f"📊 Graph saved in folder: {GRAPHS_FOLDER}/")


if __name__ == "__main__":
    main()
