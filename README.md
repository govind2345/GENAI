# Semantic Brittleness Analyzer

A web application that analyzes how Large Language Model (LLM) outputs change when prompts are perturbed. This tool measures both lexical and semantic similarity between base and perturbed outputs.

## Features

- **Interactive Web Interface**: Modern, user-friendly web UI
- **Multiple Perturbation Types**: Tests syntactic, semantic, and noise-based perturbations
- **Similarity Analysis**: Calculates both lexical and semantic similarity scores
- **Visualization**: Generates scatter plots showing similarity relationships
- **Real-time Results**: View results immediately in the browser

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up Groq API Key**:
   Make sure you have your Groq API key set as an environment variable:
   ```bash
   # Windows PowerShell
   $env:GROQ_API_KEY="your-api-key-here"
   
   # Linux/Mac
   export GROQ_API_KEY="your-api-key-here"
   ```

3. **Run the Application**:
   ```bash
   python app.py
   ```

4. **Access the Web Interface**:
   Open your browser and navigate to:
   ```
   http://localhost:5000
   ```

## Usage

1. Paste your article text into the text area
2. Click "Analyze Semantic Brittleness"
3. Wait for the analysis to complete (this may take a minute)
4. View the results including:
   - Summary statistics
   - Scatter plot visualization
   - Detailed comparison table

## Perturbation Types

The analyzer tests five different types of perturbations:

1. **Syntactic - Typo**: Introduces a typo in the prompt
2. **Syntactic - Extra punctuation**: Adds extra punctuation
3. **Semantic Slight - Reworded**: Slightly rewords the prompt
4. **Noise - Extra text**: Adds irrelevant text to the prompt
5. **Semantic Major - Entity extraction**: Changes the task entirely

## Technical Details

- **Backend**: Flask (Python)
- **LLM**: Groq API (Llama 3.1 8B Instant)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Visualization**: Matplotlib

## Project Structure

```
semantic_brittleness_project/
├── app.py                 # Flask web application
├── semantic_brittleness.py # Original CLI script
├── templates/
│   └── index.html        # Web interface
├── requirements.txt      # Python dependencies
└── README.md            # This file
```


