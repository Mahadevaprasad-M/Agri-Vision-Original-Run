
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. Load cotton disease knowledge
loader = TextLoader(
    "knowledge_base/plant_diseases.txt",
    encoding="utf-8"
)
documents = loader.load()

# 2. Divide the text into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)

# 3. Connect to the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text", base_url="http://172.19.128.1:11434"
)

# 4. Store the chunks and embeddings in ChromaDB
database = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Cotton knowledge stored successfully!")
print("Total chunks:", len(chunks))
