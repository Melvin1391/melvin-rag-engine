
# ============================================================
# DAY 1 - BASIC RAG
# DAY 2 - PART A: DOCUMENT CHUNKING
# DAY 2 - PART B: VECTOR DATABASE
# DAY 2 - PART C: SEMANTIC RETRIEVAL
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import os
import glob
import re
import shutil

import gradio as gr
import tiktoken

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "gpt-4.1-nano"
db_name = "vector_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RETRIEVAL_K = 4


# ============================================================
# DAY 1 - BASIC RAG IMPLEMENTATION
# ============================================================


# STEP 2: LOAD ENVIRONMENT VARIABLES

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY not found. Please check your .env file."
    )


# Initialize Groq client using OpenAI-compatible SDK

groq = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


# ============================================================
# DAY 1 - KEYWORD RETRIEVAL (ORIGINAL IMPLEMENTATION)
# ============================================================

# Retained for learning and comparison.
# The chatbot will use ChromaDB instead.

knowledge = {}


# Find employee documents

employee_files = glob.glob("knowledge-base/employees/*")


# Read employee documents

for filename in employee_files:

    name = Path(filename).stem.split(" ")[-1]

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Find product documents

product_files = glob.glob("knowledge-base/products/*")


# Read product documents

for filename in product_files:

    name = Path(filename).stem

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Original basic keyword retrieval

def get_relevant_context_simple(message):

    text = ''.join(
        ch for ch in message
        if ch.isalpha() or ch.isspace()
    )

    words = text.lower().split()

    relevant_context = []

    for word in words:

        if word in knowledge:
            relevant_context.append(knowledge[word])

    return relevant_context


# Original Pythonic keyword retrieval

def get_relevant_context(message):

    words = re.findall(r"[a-z0-9]+", message.lower())

    relevant_docs = [
        doc for key, doc in knowledge.items()
        if key.lower() in words
    ]

    return relevant_docs


# ============================================================
# DAY 2 - PART A: DOCUMENT LOADING
# ============================================================

print("\n--- Document Loading ---")

loader = DirectoryLoader(
    "knowledge-base",
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

print(f"Total documents loaded: {len(documents)}")


# ============================================================
# DAY 2 - PART A: KNOWLEDGE BASE STATISTICS
# ============================================================

knowledge_base_path = "knowledge-base/**/*.md"

files = glob.glob(
    knowledge_base_path,
    recursive=True
)

entire_knowledge_base = ""

for file in files:

    with open(file, "r", encoding="utf-8") as f:
        entire_knowledge_base += f.read() + "\n\n"


encoding = tiktoken.encoding_for_model(MODEL)

tokens = encoding.encode(entire_knowledge_base)

token_count = len(tokens)

print("\n--- Knowledge Base Statistics ---")
print(f"Number of files: {len(files)}")
print(f"Total characters: {len(entire_knowledge_base):,}")
print(f"Total tokens: {token_count:,}")


# ============================================================
# DAY 2 - PART A: DOCUMENT CHUNKING
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("\n--- Document Chunking ---")
print(f"Total documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")


# ============================================================
# DAY 2 - PART B: EMBEDDINGS
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


# Test embedding generation

sample_text = chunks[0].page_content

vector = embeddings.embed_query(sample_text)

print("\n--- Embedding Test ---")
print(f"Vector type: {type(vector)}")
print(f"Vector dimensions: {len(vector)}")
print(f"First 10 values: {vector[:10]}")


# Test semantic similarity

text1 = "The employee received a salary increase."
text2 = "The worker's compensation was raised."

vector1 = embeddings.embed_query(text1)
vector2 = embeddings.embed_query(text2)

similarity = cosine_similarity(
    [vector1],
    [vector2]
)[0][0]

print("\n--- Semantic Similarity Test ---")
print(f"Similarity score: {similarity}")


# ============================================================
# DAY 2 - PART B: CHROMA VECTOR DATABASE
# ============================================================

print("\n--- Initializing Chroma Vector Database ---")

# Remove the previous database before rebuilding.
# This prevents duplicate records when running the script again.

if os.path.exists(db_name):
    shutil.rmtree(db_name)


# Create the vector database from all chunks

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_name
)

print("Chroma vector database created successfully!")


# ============================================================
# DAY 2 - PART B: INSPECT VECTOR DATABASE
# ============================================================

print("\n--- Inspecting First Stored Record ---")

result = db.get(
    limit=1,
    include=["documents", "metadatas", "embeddings"]
)

print("Document:", result["documents"][0])
print("Metadata:", result["metadatas"][0])
print("Embedding dimensions:", len(result["embeddings"][0]))


collection_count = db._collection.count()

print("\n--- Vector Database Statistics ---")
print(f"Total vectors stored: {collection_count}")


# ============================================================
# DAY 2 - PART C: SEMANTIC RETRIEVAL
# ============================================================

def get_relevant_context_vector(message, k=RETRIEVAL_K):

    # Search ChromaDB for the most relevant chunks

    relevant_docs = db.similarity_search(
        query=message,
        k=k
    )

    return relevant_docs


# ============================================================
# TEST SEMANTIC RETRIEVAL
# ============================================================

print("\n--- Testing Semantic Retrieval ---")

test_query = "What are the payment terms of Apex Reinsurance?"

retrieved_docs = get_relevant_context_vector(test_query)

for index, doc in enumerate(retrieved_docs, start=1):

    print(f"\nRetrieved Chunk {index}:")
    print(f"Source: {doc.metadata.get('source', 'Unknown')}")
    print(doc.page_content)


# ============================================================
# DAY 1 - SYSTEM PROMPT
# ============================================================

SYSTEM_PREFIX = """
You represent Insurellm, the Insurance Tech company.

You are an expert in answering questions about Insurellm,
its employees, products, company information and contracts.

You will receive context retrieved from the Insurellm
knowledge base.

Follow these rules strictly:

1. Answer questions using ONLY the retrieved context.

2. Never invent, assume or fabricate information.

3. If the retrieved context does not contain the answer,
   explicitly say:

   "I couldn't find this information in the
   Insurellm knowledge base."

4. Do not use your pretrained knowledge to fill missing information.

5. If multiple documents contain conflicting information,
   explain the conflict and identify the relevant sources.

6. Give brief and accurate answers.

7. Pay attention to the document source when answering questions
   about specific employees, products or clients.

Retrieved context:
"""


# ============================================================
# DAY 2 - CONNECT SEMANTIC RETRIEVAL TO CHAT
# ============================================================

def chat(message, history):

    # Retrieve relevant chunks from ChromaDB

    relevant_docs = get_relevant_context_vector(message)

    # Check whether any documents were retrieved

    if not relevant_docs:

        return (
            "I couldn't find this information "
            "in the Insurellm knowledge base."
        )

    # Build context with source information

    context_parts = []

    for index, doc in enumerate(relevant_docs, start=1):

        source = doc.metadata.get(
            "source",
            "Unknown source"
        )

        context_parts.append(
            f"""
            Source {index}: {source}

            Content:
            {doc.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    # Combine system instructions with retrieved context

    system_message = SYSTEM_PREFIX + context

    # Convert Gradio history into API-compatible messages

    formatted_history = []

    for item in history:

        if item.get("role") in ["user", "assistant"]:

            formatted_history.append({
                "role": item["role"],
                "content": item["content"]
            })

    # Construct conversation messages

    messages = [
        {
            "role": "system",
            "content": system_message
        }
    ] + formatted_history + [
        {
            "role": "user",
            "content": message
        }
    ]

    # Send the conversation to Groq

    response = groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )

    return response.choices[0].message.content


# ============================================================
# DAY 2 - STEP: LAUNCH THE GRADIO CHATBOT
# ============================================================

print("\n--- Starting RAG Chat Interface ---")

view = gr.ChatInterface(
    fn=chat
).launch(inbrowser=True)
