import streamlit as st
from dotenv import load_dotenv
import tempfile
import os
import shutil

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="RAG Book Assistant",
    page_icon="📚",
    layout="wide"
)

DB_PATH = "chroma_db"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #FFFFFF;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #A0AEC0;
    font-size: 16px;
    margin-bottom: 30px;
}

.answer-box {
    background-color: #1E293B;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #334155;
    margin-top: 15px;
}

.source-box {
    background-color: #1E293B;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
    background-color: #2563EB;
    color: white;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "db_ready" not in st.session_state:
    st.session_state.db_ready = os.path.isdir(DB_PATH)


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings()


@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3
    )


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">📚 RAG Book Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your Personal AI Reading Companion | Ask Questions From Your PDF'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📖 Book Settings")

    st.write("Upload your PDF book to get started.")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:

        st.success("PDF uploaded successfully!")

        st.write(
            f"**File:** {uploaded_file.name}"
        )

        st.write(
            f"**Size:** {uploaded_file.size / 1024:.2f} KB"
        )

        if st.button("⚡ Create Vector Database"):

            temp_path = None

            try:

                with st.spinner("Processing your PDF..."):

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as tmp_file:

                        tmp_file.write(uploaded_file.getvalue())
                        temp_path = tmp_file.name

                    # Load PDF
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()

                    if not docs:
                        raise ValueError("No pages found in PDF.")

                    # Split documents
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(docs)

                    if not chunks:
                        raise ValueError(
                            "No text could be extracted from the PDF."
                        )

                    # Load embedding model
                    embeddings = load_embeddings()

                    # Remove previous database
                    if os.path.exists(DB_PATH):
                        shutil.rmtree(DB_PATH)

                    # Create Chroma vector database
                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        persist_directory=DB_PATH
                    )

                    st.session_state.db_ready = True
                    st.session_state.chat_history = []

                st.success("Vector Database Created Successfully! 🎉")

                st.info(
                    f"Processed {len(docs)} pages into {len(chunks)} chunks."
                )

            except Exception as e:

                st.error(f"Error: {str(e)}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()

    st.subheader("📊 Database Status")

    if st.session_state.db_ready and os.path.isdir(DB_PATH):

        st.success("Database Ready 🟢")

    else:

        st.warning("Upload a PDF and create database.")

    st.divider()

    if st.button("🗑️ Clear Chat History"):

        st.session_state.chat_history = []
        st.rerun()


# ==========================================
# MAIN CHAT INTERFACE
# ==========================================

if st.session_state.db_ready and os.path.isdir(DB_PATH):

    st.subheader("💬 Ask Questions From Your Book")

    st.caption(
        "Ask anything about your uploaded PDF. "
        "The AI will retrieve relevant information and answer."
    )

    try:

        embeddings = load_embeddings()

        vectorstore = Chroma(
            persist_directory=DB_PATH,
            embedding_function=embeddings
        )

        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )

        llm = load_llm()

        # Prompt template
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    You are a helpful AI Book Assistant.

                    Answer questions using ONLY the provided context.

                    Explain concepts clearly and in detail.

                    Use:
                    - Proper headings
                    - Bullet points
                    - Numbered lists
                    - Examples where supported by context
                    - Mathematical equations where relevant

                    If the answer is not present in the context,
                    say:
                    "I could not find the answer in the document."

                    Do not make up information.
                    """
                ),
                (
                    "human",
                    """
                    Context:
                    {context}

                    Question:
                    {question}
                    """
                )
            ]
        )

        # Display previous chat history
        for chat in st.session_state.chat_history:

            with st.chat_message("user"):
                st.write(chat["question"])

            with st.chat_message("assistant"):

                st.markdown(chat["answer"])

                with st.expander("📚 View Sources"):

                    for i, doc in enumerate(chat["sources"]):

                        page = doc.metadata.get(
                            "page", "Unknown"
                        )

                        st.markdown(
                            f"**Source {i+1} | Page {page}**"
                        )

                        st.write(doc.page_content)

                        st.divider()

        # Question input
        query = st.chat_input(
            "Ask a question about your book..."
        )

        if query:

            with st.chat_message("user"):
                st.write(query)

            with st.chat_message("assistant"):

                with st.spinner(
                    "🔍 Searching your book and generating answer..."
                ):

                    # Retrieve documents
                    docs = retriever.invoke(query)

                    # Prepare context
                    context = "\n\n".join(
                        doc.page_content for doc in docs
                    )

                    # Create prompt
                    final_prompt = prompt.invoke(
                        {
                            "context": context,
                            "question": query
                        }
                    )

                    # Generate answer
                    response = llm.invoke(final_prompt)

                    # Extract Gemini response
                    answer = response.content

                    if isinstance(answer, list):

                        answer = "\n\n".join(
                            block["text"]
                            for block in answer
                            if isinstance(block, dict)
                            and block.get("type") == "text"
                        )

                    if not isinstance(answer, str):
                        answer = str(answer)

                # Display formatted answer
                st.markdown(answer)

                # Source references
                with st.expander("📚 View Sources From Your Book"):

                    for i, doc in enumerate(docs):

                        page = doc.metadata.get(
                            "page", "Unknown"
                        )

                        st.markdown(
                            f"**Source {i+1} | Page {page}**"
                        )

                        st.write(doc.page_content)

                        st.divider()

                # Save conversation
                st.session_state.chat_history.append(
                    {
                        "question": query,
                        "answer": answer,
                        "sources": docs
                    }
                )

    except Exception as e:

        st.error(f"Something went wrong: {str(e)}")

else:

    # Welcome screen
    st.markdown(
        """
        <div style="
            background-color:#1E293B;
            padding:35px;
            border-radius:18px;
            text-align:center;
            border:1px solid #334155;
        ">

        <h2>👋 Welcome to RAG Book Assistant!</h2>

        <p style="color:#CBD5E1;font-size:17px;">
        Upload your PDF book using the sidebar,
        create your vector database, and start asking questions.
        </p>

        <h3>✨ Features</h3>

        <p>📄 PDF Document Processing</p>
        <p>🧠 HuggingFace Embeddings</p>
        <p>🔍 Semantic Document Search</p>
        <p>🤖 Gemini AI Answers</p>
        <p>📚 Source References</p>
        <p>💬 Chat History</p>

        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748B;">
        📚 RAG Book Assistant |
        Powered by LangChain, ChromaDB & Gemini
    </div>
    """,
    unsafe_allow_html=True
)
  
