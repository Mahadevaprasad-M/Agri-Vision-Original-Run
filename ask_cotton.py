from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

# Connect to Ollama embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://172.19.128.1:11434"
)

# Load the ChromaDB database
database = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Ask a question
question = "What are the symptoms of Cotton Bacterial Blight?"

# Retrieve relevant information
results = database.similarity_search(question, k=2)

# Combine retrieved information
context = "\n".join([doc.page_content for doc in results])

# Connect to Llama 3.2
llm = ChatOllama(
    model="llama3.2:3b",
    base_url="http://172.19.128.1:11434"
)

# Generate the answer
prompt = f"""
Answer using only the information provided below.

Knowledge:
{context}

Question:
{question}
"""

response = llm.invoke(prompt)

print("\nRetrieved Knowledge:")
print(context)

print("\nAI Answer:")
print(response.content)

