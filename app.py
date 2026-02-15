import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Load environment variables
load_dotenv()

# --- Helper Functions ---

def create_sample_pdf(path):
    """Creates a sample PDF with RAG specifications if it doesn't exist."""
    if os.path.exists(path):
        return

    print(f"Creating sample PDF at {path}...")
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))

    c = canvas.Canvas(path, pagesize=letter)
    width, height = letter
    y = height - 50
    margin = 50
    
    def draw_text(text, fontsize=12):
        nonlocal y
        c.setFont("Helvetica", fontsize)
        words = text.split()
        line = ""
        for word in words:
            if c.stringWidth(line + word, "Helvetica", fontsize) < (width - 2 * margin):
                line += word + " "
            else:
                c.drawString(margin, y, line)
                y -= fontsize + 5
                line = word + " "
                if y < 50:
                    c.showPage()
                    y = height - 50
        if line:
            c.drawString(margin, y, line)
            y -= fontsize + 5
            if y < 50:
                c.showPage()
                y = height - 50

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "RAG System Functional Specifications")
    y -= 30

    specs = [
        "1. Context and Objectives",
        "Retrieval-Augmented Generation (RAG) enhances Large Language Model (LLM) responses by retrieving relevant external knowledge at runtime.",
        "This system follows the LangChain RAG architecture, which separates:",
        "- The Indexing Pipeline (data preparation phase)",
        "- The Retrieval + Generation Workflow (runtime phase)",
        "",
        "2. System Architecture Overview",
        "The system is structured around two main phases:",
        "1. Indexing Pipeline: Prepares and structures knowledge for efficient retrieval.",
        "2. Retrieval and Generation Workflow: Handles user queries by retrieving relevant information and generating grounded responses.",
        "",
        "3. Indexing Pipeline",
        "3.1 Document Loading: Load documents from PDFs.",
        "3.2 Text Splitting: Split large documents into manageable chunks.",
        "3.3 Embedding Generation: Convert text chunks into dense vector embeddings.",
        "3.4 Vector Storage: Store embeddings in a vector database (FAISS).",
        "",
        "4. Retrieval and Generation Workflow",
        "4.1 User Query Processing: Accept natural language input.",
        "4.2 Query Embedding: Convert the user query into a dense embedding vector.",
        "4.3 Similarity Retrieval: Perform top-k semantic search.",
        "4.4 Prompt Construction: Combine user query and retrieved chunks.",
        "4.5 LLM Generation: Invoke a chat-capable LLM to generate response.",
        "",
        "5. Strategies",
        "The system supports Two-Step RAG, where documents are retrieved and then a response is generated.",
        "",
        "6. Quality Control",
        "Validate grounding against retrieved sources.",
    ]

    for line in specs:
        if line.startswith("1.") or line.startswith("2.") or line.startswith("3.") or line.startswith("4.") or line.startswith("5.") or line.startswith("6."):
            y -= 10
            c.setFont("Helvetica-Bold", 12)
            draw_text(line, 14)
        else:
            c.setFont("Helvetica", 12)
            draw_text(line, 12)
        
    c.save()
    print(f"PDF created at {path}")

def check_and_ingest():
    """Checks if index exists, otherwise ingests documents."""
    index_path = "faiss_index"
    pdf_path = "data/documents.pdf"

    # Ensure PDF exists
    create_sample_pdf(pdf_path)

    if os.path.exists(index_path):
        return True

    st.info("Index not found. Running ingestion...")
    
    try:
        # Document Loading
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Text Splitting
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
        )
        all_splits = text_splitter.split_documents(documents)
        
        # Embedding & Vector Storage
        # Using Local Embeddings to avoid OpenAI API requirement for this step if possible, 
        # or consistently use the same one.
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        vectorcluster = FAISS.from_documents(documents=all_splits, embedding=embeddings)
        vectorcluster.save_local(index_path)
        st.success("Ingestion completed and index saved.")
        return True
    except Exception as e:
        st.error(f"Ingestion failed: {e}")
        return False

def get_rag_chain():
    """Initializes the RAG chain."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if not os.path.exists("faiss_index"):
        return None

    # allow_dangerous_deserialization is set to True because we created the index ourselves
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever()
    
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_API_Key")
    if not api_key:
        st.error("GROQ_API_KEY not found in environment variables.")
        return None

    llm = ChatGroq(
        groq_api_key=api_key, 
        model_name="llama-3.3-70b-versatile",
        temperature=0.0
    )
    
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# --- Main Application ---

st.set_page_config(page_title="RAG System", page_icon="🤖")

st.title("🤖 RAG System")
st.caption("Retrieval-Augmented Generation with LangChain & Groq")

# Sidebar for controls
with st.sidebar:
    st.header("Settings")
    if st.button("Re-run Ingestion"):
        if os.path.exists("faiss_index"):
            import shutil
            shutil.rmtree("faiss_index")
        check_and_ingest()

# Ensure ingestion is done
if check_and_ingest():
    # Chat Interface
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the specifications..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                rag_chain = get_rag_chain()
                if rag_chain:
                    with st.spinner("Thinking..."):
                        response = rag_chain.invoke({"input": prompt})
                        full_response = response['answer']
                        message_placeholder.markdown(full_response)
                else:
                    full_response = "Error: RAG chain could not be initialized."
                    message_placeholder.error(full_response)
            except Exception as e:
                full_response = f"An error occurred: {str(e)}"
                message_placeholder.error(full_response)
                
        st.session_state.messages.append({"role": "assistant", "content": full_response})
else:
    st.warning("Please ensure documents are available and ingestion can be completed.")
