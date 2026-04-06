"""
Hybrid RAG + Fine-Tuning Pipeline
Combines the fine-tuned LLaMA-3.1-8B model with a ChromaDB Vector Store
to provide hallucination-free answers to new questions.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import torch
import warnings
import os

warnings.filterwarnings('ignore')

def prepare_vector_db():
    print("Initializing Vector Database (ChromaDB)...")
    # These are NEW cultural facts that the model was NOT trained on during fine_tune.py
    # We use RAG to inject this knowledge dynamically.
    documents = [
        "The Big Buddha in Phuket is a 45-meter-tall white marble statue sitting atop Nakkerd Hill. It was constructed primarily through public donations starting in 2004.",
        "Phang Nga Bay, located just north of Phuket, is famous for its sheer limestone karsts that jut vertically out of the emerald-green water, including the famous James Bond Island.",
        "The traditional Phuket Lobster (Phuket Mungkorn) is highly prized and differs from other lobsters due to its colorful shell and incredibly sweet, firm meat."
    ]
    
    # Use a small, efficient embedding model
    print("Downloading Embedding Model...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Store documents in the vector DB
    vectorstore = Chroma.from_texts(
        texts=documents, 
        embedding=embeddings, 
        collection_name="phuket_cultural_rag"
    )
    return vectorstore

def main():
    print("Loading Base Model in 4-bit (Pure HuggingFace mode)...")
    quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    
    # Load base model directly bypassing Unsloth kernels
    base_model = AutoModelForCausalLM.from_pretrained(
        "unsloth/Meta-Llama-3.1-8B-bnb-4bit",
        device_map="cuda",
        quantization_config=quantization_config
    )
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Meta-Llama-3.1-8B-bnb-4bit")
    
    lora_path = "models/lora_model"
    if os.path.exists(lora_path):
        print(f"Loading Fine-Tuned LoRA weights from {lora_path}...")
        model = PeftModel.from_pretrained(base_model, lora_path, device_map="cuda")
    else:
        print(f"WARNING: {lora_path} not found. Running with BASE model only.")
        model = base_model
    
    # Initialize our Vector Database
    vectorstore = prepare_vector_db()
    
    # The Question: Ask about something NOT in the fine-tuning dataset
    question = "What is the Big Buddha in Phuket made of and how tall is it?"
    print(f"\n[USER QUESTION]: {question}")
    
    # RAG Step 1: Retrieve relevant facts
    print("\n[RAG] Searching Vector Database for relevant context...")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 1})
    retrieved_docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in retrieved_docs])
    print(f"[RAG] Retrieved Context: \n{context}")
    
    # RAG Step 2: Combine context with the Alpaca prompt format our model learned
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are a knowledgeable assistant about Phuket Culture. Answer the user's question using ONLY the provided context.
Question: {question}

### Input:
{context}

### Output:
"""
    formatted_prompt = alpaca_prompt.format(question=question, context=context)
    
    print("\n[LLM] Generating response using Hybrid Model...")
    inputs = tokenizer([formatted_prompt], return_tensors="pt").to("cuda")
    
    # Generate the answer
    outputs = model.generate(**inputs, max_new_tokens=128, use_cache=True)
    
    # Decode and print just the output portion
    response = tokenizer.batch_decode(outputs)[0]
    final_answer = response.split("### Output:\n")[-1].replace("<|end_of_text|>", "").strip()
    
    print(f"\n[FINAL HYBRID ANSWER]: \n{final_answer}")

if __name__ == "__main__":
    main()
