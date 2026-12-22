import json

with open(
    "data/processed/retrieval_test.json",
    "r",
    encoding="utf-8"
) as file:
    document = json.load(file)

for chunk in document["chunks"]:
    print(f"\nCHUNK {chunk['chunk_id']}:")
    print(chunk["text"])
    print("-" * 60)