
# Day 1 - Basic RAG

# Step 1: Import the libraries we need

import glob
from pathlib import Path


# Step 2: Create an empty knowledge dictionary

knowledge = {}


# Step 3: Find all employee documents

employee_files = glob.glob("knowledge-base/employees/*")

print("Employee files found:", employee_files)


# Step 4: Read each employee document

for filename in employee_files:

    name = Path(filename).stem.split(" ")[-1]

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Step 5: Find all product documents

product_files = glob.glob("knowledge-base/products/*")

print("Product files found:", product_files)


# Step 6: Read each product document

for filename in product_files:

    name = Path(filename).stem

    with open(filename, "r", encoding="utf-8") as file:
        knowledge[name.lower()] = file.read()


# Step 7: Display the loaded knowledge

print("\nAvailable knowledge keys:")

print(knowledge.keys())

print("\n--- Employee Document ---")
print(knowledge["harper"])

print("\n--- Product Document ---")
print(knowledge["healthllm"])


# Step 8: Basic keyword retrieval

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


# Step 9: Pythonic version of keyword retrieval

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


# Step 10: Prepare additional context for the AI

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


# Step 11: Test basic retrieval

print("\n--- Testing Employee Retrieval ---")

result = get_relevant_context_simple("Who is Harper?")

for document in result:
    print(document)


# Step 12: Test retrieval using the Pythonic version

print("\n--- Testing Pythonic Retrieval ---")

result = get_relevant_context("Who is Harper?")

for document in result:
    print(document)


# Step 13: Test a question that cannot be matched by document keys

print("\n--- Testing Sales Department Search ---")

result = get_relevant_context("Who works in Sales?")

print(result)


# Step 14: Test additional context preparation

print("\n--- Testing Additional Context: Harper ---")

print(additional_context("Who is Harper?"))


print("\n--- Testing Additional Context: Sales ---")

print(additional_context("Who works in Sales?"))
