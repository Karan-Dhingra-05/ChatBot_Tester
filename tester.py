####################################################################
#   RAG Model Evaluation GUI - Ollama with GPU Acceleration
####################################################################
import os
os.environ['TRANSFORMERS_NO_TF'] = '1'

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict
import json
from datetime import datetime
import torch

# LangChain imports
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_community.document_transformers import EmbeddingsRedundantFilter, LongContextReorder
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema.retriever import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

# Knowledge Graph imports
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Evaluation metrics
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

try:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

####################################################################
#   GPU Configuration
####################################################################

def get_device():
    """Detect and configure GPU device"""
    if torch.cuda.is_available():
        device = "cuda"
        print(f"🚀 GPU DETECTED: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"   CUDA Version: {torch.version.cuda}")
    else:
        device = "cpu"
        print("⚠️  No GPU detected. Running on CPU.")
        print("   To enable GPU:")
        print("   1. Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads")
        print("   2. Install PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu118")
    return device

# Set device globally
DEVICE = get_device()

####################################################################
#   Configuration
####################################################################

NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "bhindikisabzi"

SUBGRAPH_RADIUS = 2
TOP_K_SUBGRAPHS = 5
OLLAMA_DELAY = 0.1

# GPU Batch Processing Configuration
GPU_BATCH_SIZE = 32 if DEVICE == "cuda" else 8


####################################################################
#   Core RAG Components with GPU Support
####################################################################

class AdvancedKGRetriever(BaseRetriever):
    """GPU-Accelerated KG Retriever"""
    
    base_retriever: object
    driver: object
    embedding_model: object
    top_k_subgraphs: int = 5
    device: str = "cpu"
    
    class Config:
        arbitrary_types_allowed = True
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        return self.get_relevant_documents(query)
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        documents = []
        try:
            vector_docs = self.base_retriever.get_relevant_documents(query)
            documents.extend(vector_docs)
        except Exception as e:
            print(f"Vector retrieval failed: {e}")
        
        try:
            top_subgraphs = self._retrieve_top_k_subgraphs(query)
            for i, sg_data in enumerate(top_subgraphs):
                subgraph = sg_data['subgraph']
                score = sg_data['score']
                subgraph_text = self._serialize_subgraph(subgraph)
                
                kg_doc = Document(
                    page_content=subgraph_text,
                    metadata={
                        'source': 'knowledge_graph_subgraph',
                        'seed_node': subgraph['seed_node'],
                        'importance_score': score,
                        'num_entities': len(subgraph['nodes']),
                        'num_relationships': len(subgraph['edges']),
                        'rank': i + 1
                    }
                )
                documents.append(kg_doc)
        except Exception as e:
            print(f"KG retrieval failed: {e}")
        
        return documents
    
    def _retrieve_top_k_subgraphs(self, query: str) -> List[Dict]:
        # GPU-accelerated encoding
        query_embedding = self.embedding_model.encode(
            [query], 
            device=self.device,
            show_progress_bar=False
        )[0]
        
        seed_nodes = self._identify_seed_nodes(query)
        
        if not seed_nodes:
            return []
        
        scored_subgraphs = []
        for seed_node in seed_nodes[:5]:
            try:
                subgraph = self._extract_subgraph_bfs(seed_node)
                if not subgraph['nodes']:
                    continue
                
                subgraph_text = self._serialize_subgraph(subgraph)
                subgraph_embedding = self.embedding_model.encode(
                    [subgraph_text],
                    device=self.device,
                    show_progress_bar=False
                )[0]
                
                # Move to CPU for sklearn compatibility
                if self.device == "cuda":
                    query_emb_cpu = query_embedding.cpu() if torch.is_tensor(query_embedding) else query_embedding
                    subgraph_emb_cpu = subgraph_embedding.cpu() if torch.is_tensor(subgraph_embedding) else subgraph_embedding
                else:
                    query_emb_cpu = query_embedding
                    subgraph_emb_cpu = subgraph_embedding
                
                score = float(cosine_similarity(
                    query_emb_cpu.reshape(1, -1),
                    subgraph_emb_cpu.reshape(1, -1)
                )[0][0])
                
                scored_subgraphs.append({'subgraph': subgraph, 'score': score})
            except Exception:
                continue
        
        scored_subgraphs.sort(key=lambda x: x['score'], reverse=True)
        return scored_subgraphs[:self.top_k_subgraphs]
    
    def _identify_seed_nodes(self, query: str) -> List[str]:
        query_embedding = self.embedding_model.encode(
            [query],
            device=self.device,
            show_progress_bar=False
        )[0]
        
        with self.driver.session(database="neo4j") as session:
            result = session.run("MATCH (e:Entity) RETURN e.name as name LIMIT 100")
            all_entities = [record['name'] for record in result]
        
        if not all_entities:
            return []
        
        # GPU-accelerated batch encoding
        entity_embeddings = self.embedding_model.encode(
            all_entities,
            device=self.device,
            batch_size=GPU_BATCH_SIZE,
            show_progress_bar=False
        )
        
        # Move to CPU for sklearn
        if self.device == "cuda":
            query_emb_cpu = query_embedding.cpu() if torch.is_tensor(query_embedding) else query_embedding
            entity_emb_cpu = entity_embeddings.cpu() if torch.is_tensor(entity_embeddings) else entity_embeddings
        else:
            query_emb_cpu = query_embedding
            entity_emb_cpu = entity_embeddings
        
        similarities = cosine_similarity(
            query_emb_cpu.reshape(1, -1),
            entity_emb_cpu
        )[0]
        
        sorted_indices = np.argsort(similarities)[::-1][:5]
        return [all_entities[i] for i in sorted_indices if similarities[i] > 0.4]
    
    def _extract_subgraph_bfs(self, seed_node: str) -> Dict:
        with self.driver.session(database="neo4j") as session:
            query = """
            MATCH path = (seed:Entity {name: $seed_node})-[*1..%d]-(connected:Entity)
            WITH seed, connected, relationships(path) as rels, 
                 [n in nodes(path) | n.name] as node_names,
                 length(path) as distance
            WHERE distance <= $radius
            RETURN DISTINCT 
                connected.name as entity,
                connected.type as type,
                distance,
                node_names,
                [r in rels | type(r)] as relationships
            LIMIT 50
            """ % SUBGRAPH_RADIUS
            
            result = session.run(query, seed_node=seed_node, radius=SUBGRAPH_RADIUS)
            
            subgraph = {
                'seed_node': seed_node,
                'nodes': set([seed_node]),
                'edges': [],
                'node_metadata': {}
            }
            
            for record in result:
                entity = record['entity']
                subgraph['nodes'].add(entity)
                subgraph['node_metadata'][entity] = {
                    'type': record['type'],
                    'distance': record['distance']
                }
                
                node_names = record['node_names']
                rels = record['relationships']
                
                for i in range(len(node_names) - 1):
                    edge = {
                        'source': node_names[i],
                        'target': node_names[i + 1],
                        'relation': rels[i] if i < len(rels) else 'CONNECTED'
                    }
                    subgraph['edges'].append(edge)
            
            subgraph['nodes'] = list(subgraph['nodes'])
            return subgraph
    
    def _serialize_subgraph(self, subgraph: Dict) -> str:
        lines = [f"Key Entity: {subgraph['seed_node']}", ""]
        
        lines.append("Related Entities:")
        for node in subgraph['nodes'][:10]:
            if node in subgraph['node_metadata']:
                metadata = subgraph['node_metadata'][node]
                lines.append(f"  - {node} (Type: {metadata.get('type', 'Entity')})")
        
        lines.append("\nRelationships:")
        for edge in subgraph['edges'][:10]:
            lines.append(f"  ({edge['source']}) --[{edge['relation']}]--> ({edge['target']})")
        
        return "\n".join(lines)


class RAGEvaluator:
    """GPU-Accelerated RAG evaluation metrics"""
    
    def __init__(self, device="cpu"):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction().method1
        self.device = device
    
    def exact_match(self, prediction: str, reference: str) -> float:
        return float(prediction.strip().lower() == reference.strip().lower())
    
    def contains_answer(self, prediction: str, reference: str) -> float:
        pred_lower = prediction.strip().lower()
        ref_lower = reference.strip().lower()
        return float(ref_lower in pred_lower)
    
    def rouge_scores(self, prediction: str, reference: str) -> Dict[str, float]:
        scores = self.rouge_scorer.score(reference, prediction)
        return {
            'rouge1_f': scores['rouge1'].fmeasure,
            'rouge2_f': scores['rouge2'].fmeasure,
            'rougeL_f': scores['rougeL'].fmeasure
        }
    
    def bleu_score(self, prediction: str, reference: str) -> float:
        try:
            pred_tokens = prediction.lower().split()
            ref_tokens = [reference.lower().split()]
            return sentence_bleu(ref_tokens, pred_tokens, smoothing_function=self.smoothing)
        except:
            return 0.0
    
    def bert_score_metric(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        try:
            # GPU-accelerated BERTScore
            P, R, F1 = bert_score(
                predictions, 
                references, 
                lang='en', 
                verbose=False,
                device=self.device,
                batch_size=GPU_BATCH_SIZE
            )
            return {
                'bert_precision': P.mean().item(),
                'bert_recall': R.mean().item(),
                'bert_f1': F1.mean().item()
            }
        except Exception as e:
            print(f"BERTScore error: {e}")
            return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}
    
    def semantic_similarity(self, prediction: str, reference: str, model) -> float:
        try:
            # GPU-accelerated encoding
            pred_emb = model.encode([prediction], device=self.device, show_progress_bar=False)[0]
            ref_emb = model.encode([reference], device=self.device, show_progress_bar=False)[0]
            
            # Move to CPU for sklearn
            if self.device == "cuda":
                pred_emb_cpu = pred_emb.cpu() if torch.is_tensor(pred_emb) else pred_emb
                ref_emb_cpu = ref_emb.cpu() if torch.is_tensor(ref_emb) else ref_emb
            else:
                pred_emb_cpu = pred_emb
                ref_emb_cpu = ref_emb
            
            similarity = cosine_similarity(
                pred_emb_cpu.reshape(1, -1), 
                ref_emb_cpu.reshape(1, -1)
            )[0][0]
            return float(similarity)
        except:
            return 0.0


####################################################################
#   GUI Application
####################################################################

class RAGEvaluationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("RAG Model Evaluation - Ollama with GPU")
        self.root.geometry("900x700")
        
        # Variables
        self.pdf_files = []
        self.csv_file = None
        self.vectorstore_path = None
        self.model_name = tk.StringVar(value="qwen2.5:1.5b")
        self.use_kg = tk.BooleanVar(value=False)
        self.device = DEVICE
        
        self.setup_ui()
    
    def setup_ui(self):
        # Title
        title_frame = ttk.Frame(self.root, padding="10")
        title_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        ttk.Label(title_frame, text="🧠 RAG Model Evaluation System", 
                 font=('Arial', 16, 'bold')).pack()
        
        gpu_status = "GPU ENABLED ✓" if self.device == "cuda" else "CPU Mode"
        gpu_color = 'green' if self.device == "cuda" else 'orange'
        ttk.Label(title_frame, text=f"Using Local Ollama Models - {gpu_status}",
                 font=('Arial', 10), foreground=gpu_color).pack()
        
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            ttk.Label(title_frame, text=f"GPU: {gpu_name}",
                     font=('Arial', 8), foreground='blue').pack()
        
        # Notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=10, pady=5)
        
        # Tab 1: Setup
        setup_frame = ttk.Frame(notebook, padding="10")
        notebook.add(setup_frame, text="📁 Setup")
        self.setup_tab(setup_frame)
        
        # Tab 2: Evaluation
        eval_frame = ttk.Frame(notebook, padding="10")
        notebook.add(eval_frame, text="🚀 Run Evaluation")
        self.evaluation_tab(eval_frame)
        
        # Tab 3: Results
        results_frame = ttk.Frame(notebook, padding="10")
        notebook.add(results_frame, text="📊 Results")
        self.results_tab(results_frame)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
    
    def setup_tab(self, parent):
        # Model Selection
        ttk.Label(parent, text="Ollama Model:", font=('Arial', 10, 'bold')).grid(
            row=0, column=0, sticky=tk.W, pady=5)
        
        model_frame = ttk.Frame(parent)
        model_frame.grid(row=0, column=1, pady=5, padx=5, sticky=tk.W)
        
        models = [
            "qwen2.5:1.5b",
            "qwen2.5:7b",
            "llama3.2:3b",
            "llama3.1:8b",
            "mistral:7b",
            "gemma2:9b"
        ]
        ttk.Combobox(model_frame, textvariable=self.model_name, 
                     values=models, width=30).pack(side=tk.LEFT)
        
        ttk.Label(parent, text="Make sure Ollama is running: ollama serve", 
                 font=('Arial', 8, 'italic'), foreground='blue').grid(
                     row=1, column=0, columnspan=2, sticky=tk.W, padx=20)
        
        # GPU Info
        ttk.Separator(parent, orient='horizontal').grid(row=2, column=0, columnspan=2, 
                                                        sticky=(tk.W, tk.E), pady=10)
        
        gpu_info_frame = ttk.LabelFrame(parent, text="GPU Configuration", padding="10")
        gpu_info_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        if self.device == "cuda":
            ttk.Label(gpu_info_frame, text=f"✓ GPU: {torch.cuda.get_device_name(0)}", 
                     foreground='green').pack(anchor=tk.W)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            ttk.Label(gpu_info_frame, text=f"✓ Memory: {mem_gb:.2f} GB", 
                     foreground='green').pack(anchor=tk.W)
            ttk.Label(gpu_info_frame, text=f"✓ CUDA Version: {torch.version.cuda}", 
                     foreground='green').pack(anchor=tk.W)
        else:
            ttk.Label(gpu_info_frame, text="⚠ No GPU detected - using CPU", 
                     foreground='orange').pack(anchor=tk.W)
            ttk.Label(gpu_info_frame, text="To enable GPU, install PyTorch with CUDA", 
                     font=('Arial', 8, 'italic')).pack(anchor=tk.W)
        
        # PDF Upload Section
        ttk.Separator(parent, orient='horizontal').grid(row=4, column=0, columnspan=2, 
                                                        sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(parent, text="📄 Upload PDFs for RAG Model:", 
                 font=('Arial', 10, 'bold')).grid(row=5, column=0, sticky=tk.W, pady=5)
        
        pdf_frame = ttk.Frame(parent)
        pdf_frame.grid(row=6, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(pdf_frame, text="Select PDF Files", 
                  command=self.select_pdfs).pack(side=tk.LEFT, padx=5)
        self.pdf_label = ttk.Label(pdf_frame, text="No files selected")
        self.pdf_label.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(parent, text="🔨 Create Vector Store from PDFs", 
                  command=self.create_vectorstore,
                  style='Accent.TButton').grid(row=7, column=0, columnspan=2, pady=10)
        
        # CSV Upload Section
        ttk.Separator(parent, orient='horizontal').grid(row=8, column=0, columnspan=2, 
                                                        sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(parent, text="📋 Upload Test CSV:", 
                 font=('Arial', 10, 'bold')).grid(row=9, column=0, sticky=tk.W, pady=5)
        
        csv_frame = ttk.Frame(parent)
        csv_frame.grid(row=10, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(csv_frame, text="Select CSV File", 
                  command=self.select_csv).pack(side=tk.LEFT, padx=5)
        self.csv_label = ttk.Label(csv_frame, text="No file selected")
        self.csv_label.pack(side=tk.LEFT, padx=5)
        
        # Knowledge Graph Option
        ttk.Separator(parent, orient='horizontal').grid(row=11, column=0, columnspan=2, 
                                                        sticky=(tk.W, tk.E), pady=10)
        
        ttk.Checkbutton(parent, text="🧠 Use Knowledge Graph Enhancement", 
                       variable=self.use_kg).grid(row=12, column=0, columnspan=2, 
                                                  sticky=tk.W, pady=5)
    
    def evaluation_tab(self, parent):
        ttk.Label(parent, text="Evaluation Status:", 
                 font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=5)
        
        self.status_text = scrolledtext.ScrolledText(parent, height=20, width=80, 
                                                     state='disabled')
        self.status_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.progress = ttk.Progressbar(parent, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=10)
        
        ttk.Button(parent, text="▶️  Start Evaluation", 
                  command=self.run_evaluation,
                  style='Accent.TButton').pack(pady=10)
    
    def results_tab(self, parent):
        ttk.Label(parent, text="Evaluation Results:", 
                 font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=5)
        
        self.results_text = scrolledtext.ScrolledText(parent, height=25, width=80, 
                                                      state='disabled')
        self.results_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        ttk.Button(parent, text="📁 Open Results Folder", 
                  command=self.open_results_folder).pack(pady=5)
    
    def select_pdfs(self):
        files = filedialog.askopenfilenames(
            title="Select PDF Files",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        if files:
            self.pdf_files = list(files)
            self.pdf_label.config(text=f"{len(self.pdf_files)} PDF(s) selected")
    
    def select_csv(self):
        file = filedialog.askopenfilename(
            title="Select Test CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if file:
            self.csv_file = file
            self.csv_label.config(text=Path(file).name)
    
    def log_status(self, message):
        self.status_text.config(state='normal')
        self.status_text.insert(tk.END, message + "\n")
        self.status_text.see(tk.END)
        self.status_text.config(state='disabled')
        self.root.update()
    
    def create_vectorstore(self):
        if not self.pdf_files:
            messagebox.showerror("Error", "Please select PDF files first!")
            return
        
        def process():
            try:
                self.progress.start()
                self.log_status("🔄 Creating vector store from PDFs...")
                self.log_status(f"Device: {self.device.upper()}")
                
                documents = []
                for pdf in self.pdf_files:
                    self.log_status(f"Loading: {Path(pdf).name}")
                    loader = PyPDFLoader(pdf)
                    documents.extend(loader.load())
                
                self.log_status(f"✅ Loaded {len(documents)} pages")
                
                self.log_status("🔪 Splitting documents...")
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.split_documents(documents)
                self.log_status(f"✅ Created {len(chunks)} chunks")
                
                self.log_status(f"🧮 Creating embeddings on {self.device.upper()}...")
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": self.device}
                )
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                vectorstore_dir = Path("./vectorstores") / f"rag_store_{timestamp}"
                vectorstore_dir.mkdir(parents=True, exist_ok=True)
                
                self.log_status("💾 Saving vector store...")
                Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=str(vectorstore_dir)
                )
                
                self.vectorstore_path = str(vectorstore_dir)
                self.log_status(f"✅ Vector store created: {vectorstore_dir}")
                
                messagebox.showinfo("Success", "Vector store created successfully!")
                
            except Exception as e:
                self.log_status(f"❌ Error: {str(e)}")
                messagebox.showerror("Error", str(e))
            finally:
                self.progress.stop()
        
        threading.Thread(target=process, daemon=True).start()
    
    def run_evaluation(self):
        if not self.vectorstore_path:
            messagebox.showerror("Error", "Please create vector store first!")
            return
        
        if not self.csv_file:
            messagebox.showerror("Error", "Please select test CSV file!")
            return
        
        def evaluate():
            try:
                self.progress.start()
                
                self.log_status("\n📊 Loading test dataset...")
                test_df = pd.read_csv(self.csv_file)
                self.log_status(f"✅ Loaded {len(test_df)} test questions")
                
                self.log_status(f"\n🔧 Initializing components on {self.device.upper()}...")
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": self.device}
                )
                
                embedding_model = SentenceTransformer(
                    'all-MiniLM-L6-v2',
                    device=self.device
                )
                evaluator = RAGEvaluator(device=self.device)
                
                self.log_status(f"🤖 Connecting to Ollama model: {self.model_name.get()}...")
                llm = Ollama(
                    model=self.model_name.get(),
                    temperature=0.2,
                    num_gpu=1 if self.device == "cuda" else 0
                )

                # Test Ollama connection
                try:
                    test_response = llm.invoke("Hello")
                    self.log_status("✅ Ollama connection successful!")
                except Exception as e:
                    self.log_status(f"❌ Ollama connection failed: {e}")
                    messagebox.showerror("Ollama Error", 
                        f"Could not connect to Ollama.\n\n"
                        f"Please ensure:\n"
                        f"1. Ollama is installed (https://ollama.com)\n"
                        f"2. Ollama server is running: ollama serve\n"
                        f"3. Model is downloaded: ollama pull {self.model_name.get()}")
                    return
                
                # Setup retriever
                vector_store = Chroma(
                    embedding_function=embeddings,
                    persist_directory=self.vectorstore_path
                )
                
                base_retriever = vector_store.as_retriever(
                    search_type="similarity", 
                    search_kwargs={"k": 10}
                )
                
                # Vector-Only Evaluation
                self.log_status("\n" + "="*60)
                self.log_status("EVALUATION 1: VECTOR-ONLY RAG")
                self.log_status("="*60)
                
                vector_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=base_retriever,
                    return_source_documents=True
                )
                
                vector_results = self.evaluate_chain(
                    vector_chain, test_df, evaluator, 
                    embedding_model, "Vector-Only", OLLAMA_DELAY
                )
                
                # KG-Enhanced Evaluation
                kg_results = None
                if self.use_kg.get():
                    try:
                        self.log_status("\n🔌 Connecting to Neo4j...")
                        neo4j_driver = GraphDatabase.driver(
                            NEO4J_URI,
                            auth=(NEO4J_USER, NEO4J_PASSWORD)
                        )
                        
                        self.log_status("\n" + "="*60)
                        self.log_status("EVALUATION 2: KNOWLEDGE GRAPH-ENHANCED RAG")
                        self.log_status("="*60)
                        
                        kg_retriever = AdvancedKGRetriever(
                            base_retriever=base_retriever,
                            driver=neo4j_driver,
                            embedding_model=embedding_model,
                            top_k_subgraphs=TOP_K_SUBGRAPHS,
                            device=self.device
                        )
                        
                        kg_chain = RetrievalQA.from_chain_type(
                            llm=llm,
                            chain_type="stuff",
                            retriever=kg_retriever,
                            return_source_documents=True
                        )
                        
                        kg_results = self.evaluate_chain(
                            kg_chain, test_df, evaluator,
                            embedding_model, "KG-Enhanced", OLLAMA_DELAY
                        )
                        
                        neo4j_driver.close()
                        
                    except Exception as e:
                        self.log_status(f"⚠  KG evaluation skipped: {str(e)}")
                
                # Display results
                self.display_results(vector_results, kg_results)
                
                messagebox.showinfo("Success", "Evaluation completed!")
                
            except Exception as e:
                self.log_status(f"❌ Error: {str(e)}")
                import traceback
                self.log_status(traceback.format_exc())
                messagebox.showerror("Error", str(e))
            finally:
                self.progress.stop()
        
        threading.Thread(target=evaluate, daemon=True).start()
    
    def evaluate_chain(self, chain, test_df, evaluator, embedding_model, mode, delay):
        results = []
        predictions = []
        references = []
        
        total = len(test_df)
        for idx, row in test_df.iterrows():
            question = row['question']
            ground_truth = row['answer']
            
            self.log_status(f"[{mode}] Evaluating {idx+1}/{total}: {question[:50]}...")
            
            try:
                response = chain({"query": question})
                prediction = response["result"]
                
                metrics = {
                    'question': question,
                    'ground_truth': ground_truth,
                    'prediction': prediction,
                    'exact_match': evaluator.exact_match(prediction, ground_truth),
                    'contains_answer': evaluator.contains_answer(prediction, ground_truth),
                    'bleu': evaluator.bleu_score(prediction, ground_truth),
                    'semantic_similarity': evaluator.semantic_similarity(
                        prediction, ground_truth, embedding_model
                    )
                }
                
                rouge_scores = evaluator.rouge_scores(prediction, ground_truth)
                metrics.update(rouge_scores)
                
                results.append(metrics)
                predictions.append(prediction)
                references.append(ground_truth)
                
                time.sleep(delay)
                
            except Exception as e:
                self.log_status(f"  ❌ Error: {str(e)}")
                continue
        
        # Calculate BERTScore with GPU acceleration
        self.log_status(f"[{mode}] Computing BERTScore on {self.device.upper()}...")
        bert_scores = evaluator.bert_score_metric(predictions, references)
        
        df_results = pd.DataFrame(results)
        
        aggregate = {
            'mode': mode,
            'num_questions': len(df_results),
            'exact_match': df_results['exact_match'].mean(),
            'contains_answer': df_results['contains_answer'].mean(),
            'bleu': df_results['bleu'].mean(),
            'rouge1_f': df_results['rouge1_f'].mean(),
            'rouge2_f': df_results['rouge2_f'].mean(),
            'rougeL_f': df_results['rougeL_f'].mean(),
            'semantic_similarity': df_results['semantic_similarity'].mean(),
            'bert_f1': bert_scores['bert_f1']
        }
        
        self.log_status(f"✅ [{mode}] Evaluation complete!")
        
        return {'aggregate': aggregate, 'detailed': df_results}
    
    def display_results(self, vector_results, kg_results):
        self.results_text.config(state='normal')
        self.results_text.delete(1.0, tk.END)
        
        self.results_text.insert(tk.END, "="*80 + "\n")
        self.results_text.insert(tk.END, "EVALUATION RESULTS COMPARISON\n")
        self.results_text.insert(tk.END, f"Device: {self.device.upper()}\n")
        self.results_text.insert(tk.END, "="*80 + "\n\n")
        
        metrics = [
            ('exact_match', 'Exact Match'),
            ('contains_answer', 'Contains Answer'),
            ('bleu', 'BLEU Score'),
            ('rouge1_f', 'ROUGE-1 F1'),
            ('rouge2_f', 'ROUGE-2 F1'),
            ('rougeL_f', 'ROUGE-L F1'),
            ('semantic_similarity', 'Semantic Similarity'),
            ('bert_f1', 'BERTScore F1')
        ]
        
        header = f"{'Metric':<25} {'Vector Only':<15}"
        if kg_results:
            header += f" {'KG-Enhanced':<15} {'Improvement':<15}"
        self.results_text.insert(tk.END, header + "\n")
        self.results_text.insert(tk.END, "-" * 80 + "\n")
        
        for metric_key, metric_name in metrics:
            vector_val = vector_results['aggregate'][metric_key]
            line = f"{metric_name:<25} {vector_val:<15.4f}"
            
            if kg_results:
                kg_val = kg_results['aggregate'][metric_key]
                improvement = kg_val - vector_val
                improvement_pct = (improvement / vector_val * 100) if vector_val > 0 else 0
                line += f" {kg_val:<15.4f} {improvement:+.4f} ({improvement_pct:+.1f}%)"
            
            self.results_text.insert(tk.END, line + "\n")
        
        self.results_text.insert(tk.END, "\n" + "="*80 + "\n")
        
        # Save results
        output_dir = Path("./evaluation_results")
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if kg_results:
            comparison_df = pd.DataFrame([
                vector_results['aggregate'],
                kg_results['aggregate']
            ])
            comparison_path = output_dir / f"comparison_{timestamp}.csv"
            comparison_df.to_csv(comparison_path, index=False)
            self.results_text.insert(tk.END, f"\n✅ Results saved to: {output_dir}\n")
        
        self.results_text.config(state='disabled')
    
    def open_results_folder(self):
        results_dir = Path("./evaluation_results")
        if results_dir.exists():
            import os
            import platform
            if platform.system() == 'Windows':
                os.startfile(str(results_dir))
            elif platform.system() == 'Darwin':
                os.system(f'open "{results_dir}"')
            else:
                os.system(f'xdg-open "{results_dir}"')
        else:
            messagebox.showinfo("Info", "No results folder found yet. Run evaluation first.")


####################################################################
#   Main Entry Point
####################################################################

def main():
    root = tk.Tk()
    app = RAGEvaluationGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()