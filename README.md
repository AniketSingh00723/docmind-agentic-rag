# docmind-agentic-rag
Agentic RAG app to chat with your PDFs. Built with LangGraph, LangChain, Gemini API and Streamlit. The agent decides when to search the document, refines its query if results are weak, and answers with page numbers. Features batched embeddings to handle free-tier rate limits, in-memory vector search and a simple, clean chat UI. 
Agentic RAG PDF Chat

Chat with your PDF. A LangGraph agent decides when to search the document, rewrites the query if results are weak, and answers with page numbers.

Features
Upload a PDF and ask questions about it
Agentic retrieval: searches only when needed
Answers cite page numbers
Batched embeddings to stay within free-tier rate limits
Tech Stack

Python, LangGraph, LangChain, Gemini API, Streamlit

How It Works
The PDF is split into overlapping chunks.
Chunks are embedded and stored in an in-memory vector store.
The agent calls the search_pdf tool when a question needs the document.
The agent reads the results and answers, or searches again.
needs search
final answer
Start
Agent
search_pdf tool
End
Setup
bash
git clone https://github.com/<your-username>/agentic-rag-pdf-chat.git
cd agentic-rag-pdf-chat
pip install -U streamlit langgraph langchain-core langchain-community langchain-google-genai langchain-text-splitters pypdf python-dotenv

Create a .env file in the project folder:

GOOGLE_API_KEY=your_api_key

You can get a key from Google AI Studio.

Run
bash
python -m streamlit run app.py
Limitations
Scanned (image-only) PDFs are not supported.
The index lives in memory, so it is rebuilt after a restart.
Large PDFs index slowly on the free tier because of rate limits.
Do not upload private documents on the free tier, as Google may use the content to improve its products.
