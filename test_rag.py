
from langchain_ollama import OllamaEmbeddings

# Connect Python to Ollama's embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Read our agricultural knowledge file
with open("knowledge_base/plant_diseases.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Convert the text into numerical embeddings
vector = embeddings.embed_query(text)

print("Embedding generated successfully!")
print("Number of numerical values:", len(vector))
print("First 5 values:", vector[:5])
