from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader,Docx2txtLoader,TextLoader
from typing import List
from langchain_core.documents import Document
import os


#llm = ChatGroq(model = "openai/gpt-oss-20b",api_key=os.getenv("GROQ_API_KEY"))
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

def load_and_split_doc(file_path: List[str]) -> List[Document]:
    all_documents = []

    for path in file_path:
        try:
            file_extension = os.path.splitext(path)[1].lower()

            if file_extension == '.pdf':
                loader = PyPDFLoader(path)
            elif file_extension == '.docx':
                loader = Docx2txtLoader(path)
            elif file_extension == '.txt':
                loader = TextLoader(path, encoding='utf-8')
            else:
                print(f"Unsupported file type: {path}")
                continue

            documents = loader.load()
            all_documents.extend(documents)
        
        except Exception as e:
            print(f"Error loading {path}: {e}")
    
    # Add this check
    if not all_documents:
        raise ValueError("No documents were successfully loaded")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(all_documents)
    
    return chunks

def create_vectorstore(text_chunks:List[Document],persist_directory: str):
    
    if not text_chunks:
        raise ValueError("No text chunks found")
    
    valid_chunks = [chunk for chunk in text_chunks if chunk.page_content.strip()]

    if not valid_chunks:
        raise ValueError("All text chunks are empty. Please upload files with content.")
    
    print(f"Creating vector store with {len(valid_chunks)} chunks...")

    vectorstore = Chroma.from_documents(
        embedding=embeddings,
        documents=valid_chunks,
        persist_directory=persist_directory
    )

    return vectorstore

def load_vectorstore(persist_directory: str):
    """Load an existing vectorstore from disk"""
    
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    return vectorstore