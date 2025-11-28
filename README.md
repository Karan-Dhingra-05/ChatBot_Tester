# RAG Model Evaluation GUI (Local Ollama + GPU Acceleration)

This project provides a full graphical interface (GUI) to evaluate RAG (Retrieval-Augmented Generation) systems using:
- Local LLMs via Ollama
- GPU acceleration (CUDA when available)
- Vector retrieval via ChromaDB
- Optional Knowledge Graph enhancement (Neo4j)
- Multiple evaluation metrics (BLEU, ROUGE, BERTScore, semantic similarity)
- It runs completely offline and requires no external API keys.


## Features

1. Local LLM Support (Ollama)
- Runs Qwen2.5, Llama 3, Mistral, Gemma, etc.
- No token limits
- Fully offline
- CPU and GPU support

2. GPU Acceleration
- Uses PyTorch CUDA if available
- Accelerates:
    - SentenceTransformer embeddings
    - BERTScore evaluation
    - KG retrieval similarity
- Automatically switches to CPU if no GPU detected

3. Vector Store Creation
- Upload PDF files
- Automatically chunk and embed them
- Creates a persistent ChromaDB vector store

4. RAG Evaluation
- Evaluates two modes:
    - Vector-Only RAG
    - Knowledge-Graph Enhanced RAG (optional)
- Metrics used:
    - Exact Match
    - Contains Answer
    - BLEU Score
    - ROUGE-1 / ROUGE-2 / ROUGE-L
    - Semantic Similarity
    - BERTScore F1

5. GUI Interface (Tkinter)
- Upload PDFs
- Upload CSV test dataset
- Choose Ollama model
- View evaluation logs
- Compare results visually
- Auto-save results to evaluation_results/

## Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/Karan-Dhingra-05/ChatBot_Tester.git
    ```
2. Navigate to the project directory:
    ```bash
    cd ChatBot_Tester
    ```
3. Install Dependencies:
    - Create a virtual environment:
        ```bash
        python -m venv tester
        source tester/bin/activate   # macOS/Linux
        tester\Scripts\activate      # Windows
        ```

    - Install Python requirements:
        ```bash
        pip install -r requirements.txt
        ```

    - Install PyTorch with CUDA (only if using an NVIDIA GPU):
        ```bash
        pip install torch --index-url https://download.pytorch.org/whl/cu118
        ```

4. Install Ollama + Models
- Download Ollama: https://ollama.com/download

- Pull a model (example): 
    ```bash
    ollama pull qwen2.5:7b
    ```
- Start Ollama service:
    ```bash
    ollama serve
    ```

5. Prepare Datset
- PDF Files:
Upload any number of PDFs that contain the content for your RAG chatbot
(Student handbook, academic regulations, hostel rules, etc.)
- CSV Format (Required):
question,answer

6. Run the App
    ```bash
    python tester.py
    ```


## Tech Stack
- Python
- Tkinter GUI
- Ollama (local LLMs)
- ChromaDB
- LangChain
- SentenceTransformers
- PyTorch CUDA
- Neo4j Knowledge Graph
- Metrics: BLEU, ROUGE, BERTScore