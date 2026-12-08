import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AskYourPDF",
    page_icon="📚",
    layout="wide",
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(
    """
    <style>
        .main {
            padding-top: 1rem;
        }

        .title-text {
            font-size: 42px;
            font-weight: 700;
        }

        .subtitle-text {
            color: #9aa0a6;
            font-size: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# ENV
# ==========================================

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")

# llama-3.3-70b-versatile was shut down by Groq on 16 Aug 2026.
# Model is now configurable so the next migration is a one-line .env change.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not groq_key:
    st.error(
        "GROQ_API_KEY not found. Add it to .env locally or Streamlit Secrets."
    )
    st.stop()

# ==========================================
# LLM + EMBEDDINGS
# ==========================================


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


llm = ChatGroq(
    groq_api_key=groq_key,
    model_name=GROQ_MODEL,
    temperature=0,
)

embeddings = load_embeddings()

# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_ready" not in st.session_state:
    st.session_state.pdf_ready = False

if "file_sig" not in st.session_state:
    st.session_state.file_sig = None

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title(" AskYourPDF")

    st.markdown("---")

    st.markdown(
        f"""
        ### About

        Upload one or more PDF files and chat with them.

        **Tech Stack**
        - Groq (`{GROQ_MODEL}`)
        - LangChain
        - FAISS
        - HuggingFace
        - Streamlit
        """
    )

    st.markdown("---")

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="title-text">📚 AskYourPDF</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle-text">Upload PDFs and start chatting with your documents.</div>',
    unsafe_allow_html=True,
)

st.markdown("")

# ==========================================
# PDF UPLOAD
# ==========================================

uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type=["pdf"],
    accept_multiple_files=True,
)

# Reset the index whenever the set of uploaded files changes
file_sig = (
    tuple((f.name, f.size) for f in uploaded_files)
    if uploaded_files
    else None
)

if file_sig != st.session_state.file_sig:
    st.session_state.file_sig = file_sig
    st.session_state.vectorstore = None
    st.session_state.pdf_ready = False
    st.session_state.messages = []

# ==========================================
# PROCESS PDFS
# ==========================================

if uploaded_files and not st.session_state.pdf_ready:

    with st.spinner(
        "📄 Processing PDF's, Please wait...!"
    ):

        try:

            all_docs = []

            for uploaded_file in uploaded_files:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as tmp_file:

                    tmp_file.write(uploaded_file.read())
                    pdf_path = tmp_file.name

                try:
                    loader = PyPDFLoader(pdf_path)
                    docs = loader.load()
                finally:
                    os.remove(pdf_path)

                all_docs.extend(docs)

            if len(all_docs) == 0:

                st.error(
                    "No readable content found in uploaded PDFs."
                )

                st.stop()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )

            chunks = splitter.split_documents(
                all_docs
            )

            if len(chunks) == 0:

                st.error(
                    "Unable to create chunks from uploaded PDFs."
                )

                st.stop()

            vectorstore = FAISS.from_documents(
                chunks,
                embeddings,
            )

            st.session_state.vectorstore = vectorstore
            st.session_state.pdf_ready = True

        except Exception as e:

            st.error(
                f"Error while processing PDFs: {str(e)}"
            )

            st.stop()

# ==========================================
# STATUS
# ==========================================

if not uploaded_files:

    st.info(
        "👆 Upload one or more PDF files to begin."
    )

elif st.session_state.pdf_ready:

    st.success(
        "✅ PDFs are ready. You can now ask questions."
    )

# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

# ==========================================
# CHAT SECTION
# ==========================================

if st.session_state.pdf_ready:

    question = st.chat_input(
        "Ask a question about your PDFs..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("🤖 Thinking..."):

                try:

                    docs = st.session_state.vectorstore.similarity_search(
                        question,
                        k=4
                    )

                    context = "\n\n".join(
                        [doc.page_content for doc in docs]
                    )

                    prompt = f"""
You are a helpful PDF assistant.

Answer ONLY from the provided context.

If the answer is not available in the context, respond:

"I couldn't find that information in the uploaded documents."

Context:
{context}

Question:
{question}
"""

                    response = llm.invoke(prompt)

                    answer = response.content

                    st.markdown(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Error generating response: {str(e)}"
                    )