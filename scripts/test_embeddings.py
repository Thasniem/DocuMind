
import numpy as np

from app.embeddings.embedder import generate_embeddings


texts = [
    "Python is a programming language.",
    "Python is used for software development.",
    "The weather is sunny today."
]

embeddings = generate_embeddings(texts)

# Calculate cosine similarity using normalized vectors
similarity_matrix = np.dot(embeddings, embeddings.T)

print("\nCosine Similarity Matrix:\n")
print(np.round(similarity_matrix, 3))

print("\nSimilarity comparisons:")
print(
    "Related sentences:",
    round(float(similarity_matrix[0, 1]), 3)
)
print(
    "Unrelated sentences:",
    round(float(similarity_matrix[0, 2]), 3)
)

assert similarity_matrix[0, 1] > similarity_matrix[0, 2]

print("\nSemantic similarity test passed!")
