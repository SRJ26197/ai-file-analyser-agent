import uuid
import streamlit as st
import os
import tempfile

from document_processor import process_file
from vector_store import VectorStoreManager
from rag_engine import RAGEngine


# Page configuration
st.set_page_config(
    page_title="AI File Analyser",
    page_icon="📄",
    layout="wide"
)

# Application title
st.title("📄 AI File Analyser")

st.write(
    "Upload your documents and ask questions "
    "to understand their content."
)

# Initialize session state
if "documents_ready" not in st.session_state:
    st.session_state.documents_ready = False

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None

# Generate a unique session ID for each user session
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# File upload section
st.header("1. Upload Documents")

uploaded_files = st.file_uploader(
    "Choose PDF, Word or Excel files",
    type=["pdf", "docx", "xlsx"],
    accept_multiple_files=True
)


# Process uploaded files
if st.button("Process Documents"):

    if not uploaded_files:
        st.warning("Please upload at least one document.")

    else:

        all_documents = []

        with st.spinner("Processing your documents..."):

            try:

                for uploaded_file in uploaded_files:

                    suffix = os.path.splitext(
                        uploaded_file.name
                    )[1]

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getvalue()
                        )

                        temp_path = temp_file.name

                    try:
                        documents = process_file(temp_path)

                        # Preserve original filename in metadata
                        for document in documents:
                            document.metadata["source"] = (
                                uploaded_file.name
                            )

                        all_documents.extend(documents)

                    finally:
                        os.remove(temp_path)

                if not all_documents:
                    st.warning(
                        "No readable text was found in the uploaded files."
                    )

                else:

                    # Create a unique database directory for this processing run
                    db_path = os.path.join(
                        tempfile.gettempdir(),
                        "ai_file_analyser",
                        st.session_state.session_id,
                        str(uuid.uuid4())
                    )

                    manager = VectorStoreManager(
                        persist_directory=db_path
                    )

                    manager.create_vector_store(
                        documents=all_documents,
                        reset=True
                    )

                    # Get Groq API key from Streamlit Secrets
                    try:
                        groq_api_key = st.secrets["GROQ_API_KEY"]
                    except Exception:
                        groq_api_key = os.getenv("GROQ_API_KEY")

                    if not groq_api_key:
                        raise ValueError("GROQ_API_KEY is not configured.")

                    # Pass the SAME manager to RAGEngine
                    st.session_state.rag_engine = RAGEngine(
                        vector_manager=manager,
                        api_key=groq_api_key
                    )

                    st.session_state.documents_ready = True

                    st.session_state.documents_ready = True

                    st.success(
                        f"Successfully processed {len(uploaded_files)} files!"
                    )

            except Exception as error:
                st.error(f"Processing failed: {error}")


# Display uploaded document status
if st.session_state.documents_ready:

    st.divider()

    st.header("2. Ask Questions")

    question = st.text_input(
        "Enter your question about the uploaded documents"
    )

    if st.button("Ask AI"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            with st.spinner("Analysing documents..."):

                try:

                    answer = st.session_state.rag_engine.ask(
                        question
                    )

                    st.subheader("Answer")
                    st.write(answer)

                except Exception as error:
                    st.error(f"Unable to generate answer: {error}")
