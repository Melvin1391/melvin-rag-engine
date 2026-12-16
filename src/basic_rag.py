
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