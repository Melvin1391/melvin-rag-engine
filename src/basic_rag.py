
# ============================================================
# DAY 1 - BASIC RAG
# DAY 2 - PART A: DOCUMENT CHUNKING (IN PROGRESS)
# ============================================================


# Step 1: Import the libraries we need

import os
import glob
import gradio as gr
import tiktoken
import re

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# DAY 1 - BASIC RAG IMPLEMENTATION
# ============================================================


# Step 2: Load environment variables

load_dotenv()

# Verify that the Groq API key exists
if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY not found. Please check your .env file."
    )

# Initialize Groq client using OpenAI-compatible SDK

groq = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# print("Groq client initialized successfully!")


# Step 3: Create an empty knowledge dictionary

knowledge = {}


# Step 4: Find all employee documents

employee_files = glob.glob("knowledge-base/employees/*")

# print("Employee files found:", employee_files)


# Step 5: Read each employee document

for filename in employee_files:

    name = Path(filename).stem.split(" ")[-1]

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Step 6: Find all product documents

product_files = glob.glob("knowledge-base/products/*")

# print("Product files found:", product_files)


# Step 7: Read each product document

for filename in product_files:

    name = Path(filename).stem

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Step 8: Display the loaded knowledge

# print("\nAvailable knowledge keys:")

# print(knowledge.keys())

# print("\n--- Employee Document ---")
# print(knowledge["harper"])

# print("\n--- Product Document ---")
# print(knowledge["healthllm"])


# Step 9: Basic keyword retrieval

def get_relevant_context_simple(message):

    # Remove punctuation and special characters
    text = ''.join(
        ch for ch in message
        if ch.isalpha() or ch.isspace()
    )

    # Convert the message into lowercase words
    words = text.lower().split()

    # Store documents that match the user's question
    relevant_context = []

    # Search each word in our knowledge dictionary
    for word in words:

        if word in knowledge:
            relevant_context.append(knowledge[word])

    # Return the matching documents
    return relevant_context


# Step 10: Pythonic version of keyword retrieval

def get_relevant_context(message):
    words = re.findall(r"[a-z0-9]+", message.lower())

    relevant_docs = [
        doc for key, doc in knowledge.items()
        if key.lower() in words
    ]

    return relevant_docs


# print("\n--- DEBUGGING DANIEL RETRIEVAL ---")

# print("Is Daniel in knowledge dictionary:", "park" in knowledge)

# print("Retrieved documents:")
# print(get_relevant_context("What was Daniel Park's performance rating in 2023?"))


# Step 11: Prepare additional context for the AI

def additional_context(message):

    # Retrieve documents relevant to the question
    relevant_context = get_relevant_context(message)

    # Check whether any relevant documents were found
    if not relevant_context:

        result = (
            "There is no additional context relevant "
            "to the user's question."
        )

    else:

        result = (
            "The following additional context might be relevant "
            "to the user's question:\n\n"
        )

        # Combine multiple documents into one string
        result += "\n\n".join(relevant_context)

    return result


# Step 12: Test basic retrieval

# print("\n--- Testing Employee Retrieval ---")

result = get_relevant_context_simple("Who is Harper?")

for document in result:
    print(document)


# Step 13: Test retrieval using the Pythonic version

# print("\n--- Testing Pythonic Retrieval ---")

result = get_relevant_context("Who is Harper?")

for document in result:
    print(document)


# Step 14: Test a question that cannot be matched by document keys

# print("\n--- Testing Sales Department Search ---")

result = get_relevant_context("Who works in Sales?")

print(result)


# Step 15: Test additional context preparation

# print("\n--- Testing Additional Context: Harper ---")

# print(additional_context("Who is Harper?"))


# print("\n--- Testing Additional Context: Sales ---")

# print(additional_context("Who works in Sales?"))


# ============================================================
# DAY 1 - SYSTEM PROMPT
# ============================================================


# Step 16: Define the AI's role and instructions

SYSTEM_PREFIX = """
You represent Insurellm, the Insurance Tech company.

You are an expert in answering questions about Insurellm,
its employees and its products.

You will receive additional context retrieved from the
Insurellm knowledge base.

Follow these rules strictly:

1. Answer questions using ONLY the information provided
   in the additional context.

2. Never invent, assume or fabricate information.

3. If the context does not contain the answer, explicitly say:

   "I couldn't find this information in the
   Insurellm knowledge base."

4. Do not use your pretrained knowledge to fill missing information.

5. If the retrieved context is unrelated to the question,
   do not use it to formulate an answer.

6. Give brief and accurate answers.

Relevant context:
"""


# Step 17: Display the system prompt

# print("\n--- System Prompt ---")

# print(SYSTEM_PREFIX)


# Step 18: Verify Groq client initialization

# print("\n--- Groq Configuration ---")

# print("Groq client is ready.")


# ============================================================
# DAY 2 - PART A: DOCUMENT CHUNKING
# ============================================================


# Step 21: Measure the knowledge base

knowledge_base_path = "knowledge-base/**/*.md"

files = glob.glob(knowledge_base_path, recursive=True)

# print("\n--- Knowledge Base Statistics ---")

# print(f"Number of files: {len(files)}")


# Combine all Markdown documents into one string

entire_knowledge_base = ""

for file in files:

    with open(file, "r", encoding="utf-8") as f:
        entire_knowledge_base += f.read() + "\n\n"


# Calculate total characters

# print(
#     f"Total characters: {len(entire_knowledge_base):,}"
# )


# Step 22: Count tokens in the knowledge base

MODEL = "gpt-4.1-nano"

encoding = tiktoken.encoding_for_model(MODEL)

tokens = encoding.encode(entire_knowledge_base)

token_count = len(tokens)

# print(f"Total tokens: {token_count:,}")


# ============================================================
# DAY 1 - CHAT FUNCTION
# ============================================================


# Step 19: Create the chat function

def chat(message, history):

    # Retrieve relevant documents
    relevant_context = get_relevant_context(message)

    # Check whether any relevant documents were found
    if not relevant_context:

        return (
            "I couldn't find this information "
            "in the Insurellm knowledge base."
        )

    # Combine retrieved documents into one context string
    context = "\n\n".join(relevant_context)

    # Combine system instructions with retrieved context
    system_message = SYSTEM_PREFIX + context

    # Convert Gradio history into API-compatible messages
    formatted_history = []

    for item in history:

        # Keep only role and content
        formatted_history.append({
            "role": item["role"],
            "content": item["content"]
        })

    # Construct the conversation messages
    messages = [
        {"role": "system", "content": system_message}
    ] + formatted_history + [
        {"role": "user", "content": message}
    ]

    # Send the conversation to Groq
    response = groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )

    # Extract and return the AI's response
    return response.choices[0].message.content


# ============================================================
# TEST AUTOMATIC RENEWAL RETRIEVAL
# ============================================================


# print("\n--- Testing Automatic Renewal Retrieval ---")

result = get_relevant_context("is there automatic renewal")

print(result)

if not result:
    print("No relevant documents found.")



# --- LangChain Document Loading ---

# ============================================================
# DAY 2 - PART A: DOCUMENT LOADING
# ============================================================

loader = DirectoryLoader(
    "knowledge-base",
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

# --- Splitting Documents into Chunks ---

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

# print("\n--- Inspecting First Chunk ---")
# print(chunks[0])

# print("\n--- Inspecting Second Chunk ---")
# print(chunks[1])

# print("\n--- Document Chunking ---")
# print(f"Total documents: {len(documents)}")
# print(f"Total chunks: {len(chunks)}")

# print("\n--- Inspecting First Document ---")
# print(documents[0])

# print("\n--- LangChain Knowledge Base ---")
# print(f"Total documents loaded: {len(documents)}")

# ============================================================
# DAY 1 - STEP 20: LAUNCH THE GRADIO CHATBOT
# ============================================================


# print("\n--- Starting RAG Chat Interface ---")

view = gr.ChatInterface(
    fn=chat
).launch(inbrowser=True)
