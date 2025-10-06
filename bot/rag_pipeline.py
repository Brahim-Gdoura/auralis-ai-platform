import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms.base import LLM
from typing import Optional, List
from google import genai
from google.genai import types

class GeminiGenAI(LLM):
    model_name: str = "gemini-2.0-flash-exp"
    temperature: float = 0.3
    client: object = None
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY not set")
        object.__setattr__(self, 'client', genai.Client(api_key=api_key))
    
    @property
    def _llm_type(self) -> str:
        return "gemini-genai"
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt)],
            ),
        ]
        
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_modalities=["TEXT"],
        )
        
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        
        return response.text

def load_documents():
    docs = []
    
    if not os.path.exists("data"):
        print("Warning: 'data' folder not found")
        return docs

    for file in os.listdir("data"):
        path = os.path.join("data", file)
        try:
            if file.endswith(".txt"):
                loader = TextLoader(path, encoding='utf-8')
                docs.extend(loader.load())
                print(f"Loaded: {file}")
            elif file.endswith(".pdf"):
                loader = PyPDFLoader(path)
                docs.extend(loader.load())
                print(f"Loaded: {file}")
        except Exception as e:
            print(f"Error loading {file}: {e}")

    return docs

def build_rag():
    raw_docs = load_documents()
    
    if not raw_docs:
        print("No documents found")
        return None
    
    print(f"{len(raw_docs)} document(s) loaded")
    
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = text_splitter.split_documents(raw_docs)
    print(f"{len(documents)} chunks created")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    retriever = vectorstore.as_retriever()

    print("Initializing Gemini LLM...")
    llm = GeminiGenAI(
        model_name="gemini-2.0-flash-exp",
        temperature=0.3
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    
    print("RAG pipeline ready!")
    return qa_chain