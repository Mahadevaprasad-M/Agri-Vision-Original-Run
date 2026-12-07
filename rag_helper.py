from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

OLLAMA_URL = "http://172.19.128.1:11434"

# Connect to the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=OLLAMA_URL
)

# Load the existing ChromaDB knowledge base
database = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Connect to Llama 3.2
llm = ChatOllama(
    model="llama3.2:3b",
    base_url=OLLAMA_URL,
    temperature=0.2
)



def get_rag_answer(question):
    try:
        # 1. Check whether the question is related to cotton farming
        keywords = [
            "cotton", "crop", "plant", "disease", "blight",
            "leaf", "leaves", "pest", "fungus", "fungal",
            "bacterial", "infection", "boll", "stem",
            "seedling", "irrigation", "fertilizer", "soil",
            "farming", "agriculture", "anthracnose",
            "alternaria"
        ]

        question_lower = question.lower()

        if not any(word in question_lower for word in keywords):
            return None

        # 2. Retrieve relevant cotton farming information
        documents = database.similarity_search(question, k=2)

        if not documents:
            return None

        # 3. Prepare retrieved knowledge
        context = "\n\n".join(
            doc.page_content for doc in documents
        )

        # 4. Create the prompt
        prompt = f"""
You are Agri-Vision AI, an assistant specializing in cotton farming.

Answer the farmer's question using the knowledge below.

Knowledge:
{context}

Farmer's question:
{question}

Instructions:
- Give simple, farmer-friendly answers.
- Do not invent facts that are not in the knowledge.
- If the knowledge is insufficient, clearly say so.
- Do not invent pesticide names or chemical dosages.
"""

        # 5. Generate the answer
        response = llm.invoke(prompt)

        return response.content.strip()

    except Exception as e:
        print("RAG error:", e)
        return None
