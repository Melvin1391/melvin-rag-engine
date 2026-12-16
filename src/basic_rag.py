
# Day 1 - Basic RAG

# Step 1: Import the libraries we need

import os
import glob
import gradio as gr

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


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

print("Groq client initialized successfully!")


# Step 3: Create an empty knowledge dictionary

knowledge = {}


# Step 4: Find all employee documents

employee_files = glob.glob("knowledge-base/employees/*")

print("Employee files found:", employee_files)


# Step 5: Read each employee document

for filename in employee_files:

    name = Path(filename).stem.split(" ")[-1]

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Step 6: Find all product documents

product_files = glob.glob("knowledge-base/products/*")

print("Product files found:", product_files)


# Step 7: Read each product document

for filename in product_files:

    name = Path(filename).stem

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Step 8: Display the loaded knowledge

print("\nAvailable knowledge keys:")

print(knowledge.keys())

print("\n--- Employee Document ---")
print(knowledge["harper"])

print("\n--- Product Document ---")
print(knowledge["healthllm"])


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

    # Remove punctuation and special characters
    text = ''.join(
        ch for ch in message
        if ch.isalpha() or ch.isspace()
    )

    # Convert the message into lowercase words
    words = text.lower().split()

    # Retrieve matching documents using list comprehension
    return [
        knowledge[word]
        for word in words
        if word in knowledge
    ]


# Step 11: Prepare additional context for the AI

def additional_context(message):

    # Retrieve documents relevant to the question
    relevant_context = get_relevant_context(message)

    # Check whether any relevant documents were found
    if not relevant_context:

        result = "There is no additional context relevant to the user's question."

    else:

        result = (
            "The following additional context might be relevant "
            "to the user's question:\n\n"
        )

        # Combine multiple documents into one string
        result += "\n\n".join(relevant_context)

    return result


# Step 12: Test basic retrieval

print("\n--- Testing Employee Retrieval ---")

result = get_relevant_context_simple("Who is Harper?")

for document in result:
    print(document)


# Step 13: Test retrieval using the Pythonic version

print("\n--- Testing Pythonic Retrieval ---")

result = get_relevant_context("Who is Harper?")

for document in result:
    print(document)


# Step 14: Test a question that cannot be matched by document keys

print("\n--- Testing Sales Department Search ---")

result = get_relevant_context("Who works in Sales?")

print(result)


# Step 15: Test additional context preparation

print("\n--- Testing Additional Context: Harper ---")

print(additional_context("Who is Harper?"))


print("\n--- Testing Additional Context: Sales ---")

print(additional_context("Who works in Sales?"))


# Step 16: Define the AI's role and instructions

SYSTEM_PREFIX = """
You represent Insurellm, the Insurance Tech company.
You are an expert in answering questions about Insurellm; its employees and its products.
You are provided with additional context that might be relevant to the user's question.
Give brief, accurate answers. If you don't know the answer, say so.

Relevant context:
"""


# Step 17: Display the system prompt

print("\n--- System Prompt ---")

print(SYSTEM_PREFIX)


# Step 18: Verify Groq client initialization

print("\n--- Groq Configuration ---")

print("Groq client is ready.")


# Step 19: Create the chat function

def chat(message, history):

    # Combine system instructions with retrieved context
    system_message = SYSTEM_PREFIX + additional_context(message)

    # Construct the conversation messages
    messages = [
        {"role": "system", "content": system_message}
    ] + history + [
        {"role": "user", "content": message}
    ]

    # Send the conversation to Groq
    response = groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )

    # Extract and return the AI's response
    return response.choices[0].message.content


# Step 20: Test the RAG chat function
# Step 20: Launch the Gradio chatbot


print("\n--- Starting RAG Chat Interface ---")

view = gr.ChatInterface(
    fn=chat
).launch(inbrowser=True)
