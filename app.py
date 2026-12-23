
import os
import traceback
import streamlit as st

from settings import DB_PATH, DATA_FOLDER


# Page configuration
st.set_page_config(
    page_title="RTI Citizen Assistant",
    page_icon="📘",
    layout="wide"
)


# Custom CSS
st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
    color: #15263C;
}

[data-testid="stHeader"] {
    background-color: #F5F7FB;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1100px;
    padding-top: 2rem;
}

.main-header {
    background-color: #153553;
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 20px;
}

.main-header h1 {
    color: white !important;
    font-size: 35px;
}

.main-header p {
    color: #DCE8F5;
    font-size: 17px;
}

[data-testid="stChatMessage"] {
    background-color: white;
    border: 1px solid #DCE4EE;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] textarea {
    color: #15263C !important;
}

</style>
""", unsafe_allow_html=True)


# Application header
st.markdown("""
<div class="main-header">
    <h1>📘 RTI Citizen Assistant</h1>
    <p>Search RTI documents using Hybrid RAG and Generative AI.</p>
</div>
""", unsafe_allow_html=True)

st.caption("Educational information only. Not legal advice.")


# Debugging configuration
with st.sidebar:

    st.header("System Diagnostics")

    DEBUG_MODE = st.checkbox(
        "Enable Debug Mode",
        value=True
    )

    st.divider()

    # Check PDF documents
    pdf_files = list(DATA_FOLDER.glob("*.pdf"))

    if pdf_files:
        st.success(f"PDF documents: {len(pdf_files)}")
    else:
        st.error("No PDF documents found.")

    # Check database
    if DB_PATH.is_dir():
        st.success("Qdrant database folder found.")
    else:
        st.error("Qdrant database folder not found.")

    # Check Groq API configuration
    try:

        api_key = (
            os.getenv("GROQ_API_KEY")
            or st.secrets.get("GROQ_API_KEY", "")
        )

        if api_key.startswith("gsk_"):

            st.success("Groq API key format detected.")

        else:

            st.error("Missing or incorrect Groq API key.")

        model = (
            os.getenv("GROQ_MODEL")
            or st.secrets.get(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
            )
        )

        st.write("Groq Model:", model)

    except Exception as error:

        st.error("Unable to read secrets.toml.")

        if DEBUG_MODE:
            st.write("Error type:", type(error).__name__)

    st.divider()

    if st.button("Reload Application"):

        st.cache_resource.clear()
        st.rerun()


# Import RAG backend
try:

    from rag import get_hybrid_rag_chain

except Exception as error:

    st.error("Unable to load rag.py")

    if DEBUG_MODE:

        st.write("Error type:", type(error).__name__)

        st.code(
            "".join(traceback.format_tb(error.__traceback__))
        )

    st.stop()


# Initialize session state
if "messages" not in st.session_state:

    st.session_state.messages = []


# Database status and clear chat
col1, col2 = st.columns([4, 1])

with col1:

    if DB_PATH.is_dir():

        st.caption("🟢 Knowledge base directory available")

    else:

        st.warning(
            "Knowledge base not ready. "
            "Run python build.py first."
        )

with col2:

    if st.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()


# Display source documents
def show_sources(sources):

    if not sources:
        return

    with st.expander("📚 Retrieved Source Documents"):

        for index, source in enumerate(sources, start=1):

            st.markdown(f"**Source {index}**")

            st.write("Document:", source["file"])

            st.write("PDF Page:", source["page"])

            st.text(source["excerpt"])

            st.divider()


# Extract retrieved documents
def extract_sources(documents):

    sources = []

    for doc in documents:

        sources.append({

            "file": doc.metadata.get(
                "source_file", "Unknown"
            ),

            "page": doc.metadata.get(
                "page", "Unknown"
            ),

            "excerpt": doc.page_content

        })

    return sources


# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.text(message["content"])

        else:

            st.markdown(message["content"])

        show_sources(
            message.get("sources", [])
        )


# Chat input
question = st.chat_input(

    "Ask a question about RTI...",

    max_chars=1500,

    disabled=False

)


# Handle user question
if question and question.strip():

    question = question.strip()

    with st.chat_message("user"):

        st.text(question)


    st.session_state.messages.append({

        "role": "user",

        "content": question

    })


    with st.chat_message("assistant"):

        if not DB_PATH.is_dir():

            st.error(
                "Knowledge base not available. "
                "Run python build.py first."
            )

        else:

            try:

                with st.spinner(
                    "Searching RTI documents..."
                ):

                    # Load RAG chain
                    rag_chain = get_hybrid_rag_chain()

                    # Generate answer
                    result = rag_chain.invoke(question)

                    # Handle dictionary output
                    if isinstance(result, dict):

                        answer = result.get(
                            "answer",
                            "No answer generated."
                        )

                        documents = result.get(
                            "documents",
                            []
                        )

                        sources = extract_sources(
                            documents
                        )

                    else:

                        answer = str(result)

                        sources = []


                # Display answer
                st.markdown(answer)

                show_sources(sources)


                # Save answer
                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources

                })


            except Exception as error:

                st.error("Unable to generate an answer.")

                status = getattr(
                    error,
                    "status_code",
                    None
                )

                if status == 401:

                    st.warning("Groq authentication failed.")

                elif status == 404:

                    st.warning("Groq model unavailable.")

                elif status == 429:

                    st.warning("Groq API rate limit reached.")

                elif isinstance(error, FileNotFoundError):

                    st.warning("Required file or database missing.")


                # Temporary debugging
                if DEBUG_MODE:

                    st.subheader("Debug Information")

                    st.write(
                        "Error Type:",
                        type(error).__name__
                    )

                    st.write(
                        "HTTP Status:",
                        status
                    )

                    st.code(
                        "".join(
                            traceback.format_tb(
                                error.__traceback__
                            )
                        ),
                        language="python"
                    )

                    st.caption(
                        "Debug mode hides raw exception "
                        "messages to protect API credentials."
                    )
