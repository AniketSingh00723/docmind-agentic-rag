import tempfile
from pathlib import Path
import tempfile
import time
from pathlib import Path
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-001"

SYSTEM_PROMPT = (
    "You answer questions about the user's PDF. "
    "For anything about the document, call search_pdf first. "
    "If the results are not relevant, rewrite the query and search once more. "
    "Answer only from the results and mention page numbers. "
    "If the answer is not there, say so. "
    "For greetings or small talk, reply directly without searching."
)

def build_retriever(pdf_bytes: bytes):
    """PDF -> pages -> chunks -> embeddings (batches mein) -> retriever."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "doc.pdf"
        path.write_bytes(pdf_bytes)
        pages = PyPDFLoader(str(path)).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("PDF mein text nahi mila (scanned PDF ho sakta hai).")

    store = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model=EMBED_MODEL))
    batch_size = 80
    progress = st.progress(0.0)

    for start in range(0, len(chunks), batch_size):
        if start:
            time.sleep(65)  # per-minute limit reset hone do
        store.add_documents(chunks[start:start + batch_size])
        progress.progress(min((start + batch_size) / len(chunks), 1.0))

    return store.as_retriever(search_kwargs={"k": 4})


def build_graph(retriever):
    @tool
    def search_pdf(query: str) -> str:
        """Search the uploaded PDF and return the most relevant passages."""
        docs = retriever.invoke(query)
        return "\n\n".join(
            f"[Page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
        )

    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL).bind_tools([search_pdf])

    def agent(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [llm.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode([search_pdf]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tools ya END
    graph.add_edge("tools", "agent")
    return graph.compile()


st.title("Chat with your PDF")
uploaded = st.file_uploader("PDF upload karo", type="pdf")

if uploaded is None:
    st.stop()

if st.session_state.get("file_id") != uploaded.file_id:
    with st.spinner("PDF index ho raha hai..."):
        try:
            st.session_state.graph = build_graph(build_retriever(uploaded.getvalue()))
        except Exception as error:
            st.error(f"Error: {error}")
            st.stop()
    st.session_state.file_id = uploaded.file_id
    st.session_state.history = []

for msg in st.session_state.history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    st.chat_message(role).write(msg.content)

if question := st.chat_input("Sawaal pucho"):
    st.chat_message("user").write(question)
    user_msg = HumanMessage(content=question)
    with st.spinner("Soch raha hoon..."):
        try:
            result = st.session_state.graph.invoke(
                {"messages": st.session_state.history + [user_msg]},
                config={"recursion_limit": 8},
            )
        except Exception as error:
            st.error(f"Error: {error}")
            st.stop()
    answer = AIMessage(content=result["messages"][-1].text)
    st.chat_message("assistant").write(answer.content)
    st.session_state.history += [user_msg, answer]