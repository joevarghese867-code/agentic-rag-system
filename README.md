# Agentic RAG System with Iterative Self-Verification

A production-ready Retrieval-Augmented Generation (RAG) system that uses LangGraph to implement an agentic workflow with self-verification loops. The system automatically verifies its responses against source documents and regenerates answers when hallucinations are detected.

## 🌟 Features

- **Agentic Architecture**: Built with LangGraph for complex multi-step workflows
- **Self-Verification Loop**: Automatically validates answers against source documents
- **Iterative Refinement**: Regenerates responses up to 2 times if not supported by context
- **Multi-Format Support**: Handles PDF, DOCX, and TXT files
- **Persistent Storage**: Vector embeddings saved to disk for session management
- **RESTful API**: FastAPI backend with clean endpoint design
- **Hallucination Prevention**: Strict verification ensures answers are grounded in source material

## 🏗️ Architecture

```
┌─────────────┐
│   Upload    │
│   Files     │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Document   │
│  Processing │
└──────┬──────┘
       │
       ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  Retriever  │─────▶│   Answer    │─────▶│   Verify    │
│    Node     │      │    Node     │      │    Node     │
└─────────────┘      └─────────────┘      └──────┬──────┘
                                                  │
                                    ┌─────────────┼─────────────┐
                                    │             │             │
                              SUPPORTED    NOT_SUPPORTED   MAX_ATTEMPTS
                                    │             │             │
                                    ▼             ▼             ▼
                               ┌────────┐  ┌─────────────┐ ┌────────┐
                               │  END   │  │ Regenerate  │ │  Exit  │
                               └────────┘  │    Node     │ └────────┘
                                           └──────┬──────┘
                                                  │
                                                  └──────▶ Verify Node
```

## 🛠️ Tech Stack

- **Framework**: FastAPI
- **LLM Orchestration**: LangChain, LangGraph
- **LLM Provider**: Groq (gpt-oss-20b)
- **Embeddings**: HuggingFace (sentence-transformers/all-MiniLM-L6-v2)
- **Vector Database**: ChromaDB
- **Document Loaders**: PyPDF, Docx2txt, TextLoader

## 📋 Prerequisites

- Python 3.8+
- Groq API Key

## 🚀 Installation

1. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
```bash
# Create .env file
echo "GROQ_API_KEY=your_groq_api_key_here" > .env
```

## 📦 Dependencies

```txt
fastapi
uvicorn
langchain
langchain-groq
langchain-huggingface
langchain-chroma
langchain-community
chromadb
python-dotenv
python-multipart
pypdf
python-docx
sentence-transformers
```

## 🎯 Usage

### 1. Start the Server

```bash
python main.py
# or
uvicorn main:app --reload
```

Server runs at: `http://localhost:8000`

### 2. Upload Documents

```bash
curl -X POST "http://localhost:8000/UploadPDF" \
  -F "files=@document.pdf" \
  -F "files=@report.docx" \
  -F "files=@notes.txt"
```

**Response:**
```json
{
  "message": "Files uploaded successfully",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "files_processed": 3,
  "chunks_created": 45
}
```

### 3. Query the System

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "query": "What are the main findings in the document?"
  }'
```

**Response:**
```json
{
  "answer": "The main findings include...",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "query": "What are the main findings in the document?",
  "verdict": "SUPPORTED",
  "reason": "",
  "attempts": 0
}
```

## 📁 Project Structure

```
agentic-rag-system/
├── main.py                      # FastAPI application
├── rag_pipeline.py              # Document processing & vectorstore
├── graph/
│   ├── state.py                 # State definition
│   └── graph.py                 # LangGraph workflow
├── nodes/
│   ├── retriever_node.py        # Document retrieval
│   ├── answer_node.py           # Answer generation
│   ├── verify_node.py           # Response verification
│   ├── regenerate_node.py       # Answer regeneration
│   └── exit_node.py             # Fallback handler
├── chroma_db/                   # Vector database storage
├── temp/                        # Temporary file uploads
├── .env                         # Environment variables
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🔄 Workflow Details

### 1. **Retriever Node**
- Loads vectorstore from disk
- Uses MMR (Maximal Marginal Relevance) search
- Retrieves top 5 most relevant document chunks

### 2. **Answer Node**
- Generates answer using ONLY retrieved context
- Strictly follows source material
- No external knowledge or assumptions

### 3. **Verify Node**
- Validates answer against retrieved documents
- Returns verdict: `SUPPORTED` or `NOT_SUPPORTED`
- Provides reasoning if unsupported

### 4. **Regenerate Node**
- Triggered if verification fails
- Uses verifier feedback to improve answer
- Maximum 2 regeneration attempts

### 5. **Exit Node**
- Activated after max attempts reached
- Returns: "Insufficient information in the provided documents."

## 🎛️ Configuration

### Retrieval Parameters
```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20}
)
```

### Text Chunking
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
```

### Verification Attempts
```python
MAX_ATTEMPTS = 2  # Configurable in verify_node.py
```

## 🔐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API information |
| `POST` | `/UploadPDF` | Upload documents (PDF/DOCX/TXT) |
| `POST` | `/chat` | Query the RAG system |

## 🧪 Example Use Cases

### Academic Research
```bash
# Upload research papers
curl -X POST "http://localhost:8000/UploadPDF" \
  -F "files=@paper1.pdf" \
  -F "files=@paper2.pdf"

# Query findings
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "...", "query": "What methodologies were used?"}'
```

### Business Reports
```bash
# Upload quarterly reports
curl -X POST "http://localhost:8000/UploadPDF" \
  -F "files=@Q1_report.docx" \
  -F "files=@Q2_report.docx"

# Query metrics
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "...", "query": "What was the revenue growth?"}'
```

## 🚧 Limitations

- **No conversation memory**: Each query is independent (planned feature)
- **Single-session processing**: One vectorstore per session
- **English-only**: Optimized for English documents
- **File size limits**: Recommended < 50MB per file

## 🔮 Future Enhancements

- [ ] Conversation memory/history
- [ ] Multi-turn dialogue support
- [ ] Source citation with page numbers
- [ ] Query rewriting for better retrieval
- [ ] Streaming responses
- [ ] Multi-user authentication
- [ ] Docker containerization
- [ ] Advanced re-ranking strategies

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Your Name**
- GitHub: https://github.com/joevarghese867-code
- LinkedIn: https://www.linkedin.com/in/joe-varghese-081b58369/

## 🙏 Acknowledgments

- Built with [LangChain](https://langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/)
- Powered by [Groq](https://groq.com/)
- Vector storage by [ChromaDB](https://www.trychroma.com/)

---

⭐ If you find this project useful, please consider giving it a star!