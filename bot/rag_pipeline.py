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

# ✅ Wrapper pour la nouvelle API google-genai
class GeminiGenAI(LLM):
    """Wrapper pour l'API google-genai officielle"""
    
    model_name: str = "gemini-2.0-flash-exp"
    temperature: float = 0.3
    client: object = None  # ✅ Déclaration de l'attribut pour Pydantic
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY ou GOOGLE_API_KEY non défini")
        # Utiliser object.__setattr__ pour contourner Pydantic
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

# ✅ Load all documents from /data
def load_documents():
    docs = []
    
    if not os.path.exists("data"):
        print("❌ Le dossier 'data' n'existe pas!")
        return docs

    for file in os.listdir("data"):
        path = os.path.join("data", file)
        try:
            if file.endswith(".txt"):
                loader = TextLoader(path, encoding='utf-8')
                docs.extend(loader.load())
                print(f"✅ Chargé: {file}")
            elif file.endswith(".pdf"):
                loader = PyPDFLoader(path)
                docs.extend(loader.load())
                print(f"✅ Chargé: {file}")
        except Exception as e:
            print(f"⚠️ Erreur avec {file}: {e}")

    return docs

# ✅ Build the RAG pipeline
def build_rag():
    print("🔄 Chargement des documents...")
    raw_docs = load_documents()
    
    if not raw_docs:
        print("❌ Aucun document trouvé!")
        return None
    
    print(f"📚 {len(raw_docs)} document(s) chargé(s)\n")
    
    print("🔄 Découpage en chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = text_splitter.split_documents(raw_docs)
    print(f"✂️ {len(documents)} chunks créés\n")

    print("🔄 Création des embeddings locaux (HuggingFace)...")
    # ✅ Utiliser des embeddings locaux GRATUITS (pas de quota)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    print("🔄 Construction de l'index FAISS...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    retriever = vectorstore.as_retriever()

    print("🔄 Initialisation du LLM Gemini...")
    # ✅ Utiliser la nouvelle API google-genai
    llm = GeminiGenAI(
        model_name="gemini-2.0-flash-exp",
        temperature=0.3
    )

    print("🔄 Création de la chaîne QA...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    
    print("✅ Pipeline RAG prêt!\n")
    return qa_chain

if __name__ == "__main__":
    # Vérifier la clé API
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("⚠️ Variable d'environnement manquante!")
        print("Définissez GEMINI_API_KEY ou GOOGLE_API_KEY\n")
        
        api_key = input("Entrez votre clé API (ou Entrée pour quitter): ")
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
        else:
            exit(1)
    
    qa = build_rag()
    
    if qa:
        print("=" * 70)
        #query = "What are the sustainability goals of GreenLogistics?"
        query = "Is it possible to have the Jacket F?"
        print(f"❓ Question: {query}\n")
        
        try:
            response = qa({"query": query})
            
            print("💡 Réponse:")
            print(response["result"])
            
            print("\n" + "=" * 70)
            print("📄 Sources utilisées:")
            for i, doc in enumerate(response["source_documents"], 1):
                print(f"\n[Source {i}]")
                print(doc.page_content[:200] + "...")
        except Exception as e:
            print(f"❌ Erreur lors de la génération: {e}")