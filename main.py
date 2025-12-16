from fastapi import FastAPI,UploadFile,File,HTTPException
from pydantic import BaseModel
import uuid
from rag_pipeline import load_and_split_doc,create_vectorstore
from graph.graph import graph
from typing import List
import os
from fastapi.middleware.cors import CORSMiddleware
import shutil

app = FastAPI(title = "Agentic RAG System")

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"]
)

class ChatRequest(BaseModel):
    query:str
    session_id:str


@app.post("/UploadPDF")
async def upload_pdf(files: List[UploadFile] = File(...)):

    session_id = str(uuid.uuid4())
    temp_dir = f"./temp/{session_id}"  # Create session-specific temp dir
    os.makedirs(temp_dir, exist_ok=True)
    
    temp_files = []
    allowed_extensions = ['.pdf', '.docx', '.txt']

    for file in files:
        file_extension = os.path.splitext(file.filename)[1].lower()

        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {file_extension}. Allowed: PDF, DOCX, TXT"
            )

        temp_path = os.path.join(temp_dir, file.filename)

        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        temp_files.append(temp_path)

    try:
        text_chunks = load_and_split_doc(temp_files)
        
        persist_directory = f"./chroma_db/{session_id}"
        os.makedirs(persist_directory, exist_ok=True)
        create_vectorstore(text_chunks, persist_directory)

        return {
            "message": "Files uploaded successfully",
            "session_id": session_id,
            "files_processed": len(files),
            "chunks_created": len(text_chunks)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Clean up entire temp directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

@app.post("/chat")
async def chat(request:ChatRequest):

    persist_directory = f"./chroma_db/{request.session_id}"

    if not os.path.exists(persist_directory):
        raise HTTPException(status_code=404,detail= "session not found. please upload PDF First")
    
    try:
        initial_state={
            "query": request.query,
            "session_id": request.session_id,
            "documents": [],
            "answer": "",
            "verdict": "",
            "reason": "",
            "attempts": 0
        }

        result = graph.invoke(initial_state)

        return{
            "answer": result["answer"],
            "session_id": request.session_id,
            "query": result["query"],
            "verdict": result["verdict"],  # SUPPORTED or NOT_SUPPORTED
            "reason": result["reason"],  # Explanation if NOT_SUPPORTED
            "attempts": result["attempts"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)