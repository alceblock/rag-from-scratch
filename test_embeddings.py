from src.embeddings import (
    embed_documents,
    embed_query
)

texts = [
    "The employee is entitled to 25 days of annual leave.",
    "The firewall protects the corporate network."
]

document_embeddings = embed_documents(texts)

query_embedding = embed_query(
    "How many days of annual leave does the employee get?"
)

print("Numer of embeddings:", len(document_embeddings))
print("Embedding dimension:", len(document_embeddings[0]))
print("Query dimension:", len(query_embedding))

print("\nFirst 5 values:")
print(document_embeddings[0][:5])