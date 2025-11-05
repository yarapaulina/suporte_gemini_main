import os
import shutil
from dotenv import load_dotenv
from time import time
import streamlit as st
import chromadb
from langchain_community.document_loaders.text import TextLoader
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    Docx2txtLoader,
)

from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings 
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_openai import OpenAIEmbeddings, AzureOpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

DB_DIR = "./database"

load_dotenv()

os.environ["USER_AGENT"] = "myagent"
DB_DOCS_LIMIT = 10


def stream_llm_response(llm_stream, messages):
    response_message = ""

    for chunk in llm_stream.stream(messages):
        response_message += chunk.content
        yield chunk

    st.session_state.messages.append({"role": "assistant", "content": response_message})



def get_or_create_vector_db(docs=None, collection_name="rag_collection"):
    
    try:
        embedding = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    except Exception as e:
        st.error(f"Erro ao inicializar GoogleGenerativeAIEmbeddings: {e}")
        st.error("Verifique se a GOOGLE API KEY está no .env e tem as permissões corretas.")
        return None

    
    if os.path.exists(DB_DIR):
        print(f"Loading existing vector db store from {DB_DIR}...")

        vector_db = Chroma(
    
            persist_directory=DB_DIR,
            embedding_function=embedding,
            collection_name=collection_name,
        )

        if docs is not None and docs:
            print("Adding new documents to existing vector store...")
            vector_db.add_documents(documents=docs)

    elif docs is not None:
        print(f"Creating new vector store at {DB_DIR}...")
        os.makedirs(DB_DIR, exist_ok=True)
        
        vector_db = Chroma.from_documents(
            documents=docs,
            embedding=embedding,
            collection_name=collection_name,
            persist_directory=DB_DIR,
        )
    else:
        raise FileNotFoundError("Vector database not found, and no documents provided to create one.")
    return vector_db



def _split_and_load_docs(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=1000,
    )

    document_chunks = text_splitter.split_documents(docs)

    document_chunks = [chunk for chunk in document_chunks if chunk.page_content.strip()]


    if not document_chunks:
        st.error(
            "No valid document content found after splitting. Please check your input documents."
        )
        return

    if "vector_db" not in st.session_state:
        st.session_state.vector_db = get_or_create_vector_db(document_chunks)
    else:
        st.session_state.vector_db.add_documents(document_chunks)


def load_doc_to_db():
    if "rag_docs" in st.session_state and st.session_state.rag_docs:
        docs = []
    
        if "rag_sources" not in st.session_state:
            st.session_state.rag_sources = []
        for doc_file in st.session_state.rag_docs:
            if doc_file.name not in st.session_state.rag_sources:
                if len(st.session_state.rag_sources) < DB_DOCS_LIMIT:
                    os.makedirs("source_files", exist_ok=True)
                    file_path = f"./source_files/{doc_file.name}"
                    with open(file_path, "wb") as file:
                        file.write(doc_file.read())

                    try:
                        if doc_file.type == "application/pdf":
                            loader = PyPDFLoader(file_path)
                        elif doc_file.name.endswith(".docx"):
                            loader = Docx2txtLoader(file_path)
                        elif doc_file.type in ["text/plain", "text/markdown"]:
                            loader = TextLoader(file_path)
                        else:
                            st.warning(f"Document type {doc_file.type} not supported.")
                            continue

                        docs.extend(loader.load())
                        st.session_state.rag_sources.append(doc_file.name)

                    except Exception as e:
                        st.toast(
                            f"Error loading document {doc_file.name}: {e}", icon="⚠️"
                        )
                        print(f"Error loading document {doc_file.name}: {e}")

                    finally:
                        os.remove(file_path)
                else:
                    st.error(f"Maximum number of documents reached ({DB_DOCS_LIMIT}).")
        if docs:
            _split_and_load_docs(docs)
            st.toast(
                f"Document *{str([doc_file.name for doc_file in st.session_state.rag_docs])[1:-1]}* loaded successfully.",
                icon="✅",
            )


def load_url_to_db():
    if "rag_url" in st.session_state and st.session_state.rag_url:
        url = st.session_state.rag_url
        docs = []
        if "rag_sources" not in st.session_state:
            st.session_state.rag_sources = []
        if url not in st.session_state.rag_sources:
            if len(st.session_state.rag_sources) < 10:
                try:
                    loader = WebBaseLoader(url)
                    docs.extend(loader.load())
                    st.session_state.rag_sources.append(url)
                except Exception as e:
                    st.error(f"Error loading document from {url}: {e}")

                if docs:
                    _split_and_load_docs(docs)
                    st.toast(
                        f"Document from URL *{url}* loaded successfully.", icon="✅"
                    )
            else:
                st.error("Maximum number of documents reached (10).")
            return None

def initialize_llm(model_name="gemini-1.5-flash", temperature=0.3):
    """Initializes and returns the Gemini LLM."""
    try:
        
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            streaming=True,
        )
        return llm
    except Exception as e:
        st.error(f"Erro ao inicializar o modelo Gemini: {e}")
        st.error("Verifique se a GOOGLE_API_KEY está correta no seu arquivo .env")
        return None



def _get_context_retriever_chain(vector_db, llm):
    retriever = vector_db.as_retriever()
    prompt = ChatPromptTemplate.from_messages(
        [
            MessagesPlaceholder(variable_name="messages"),
            ("user", "{input}"),
            (
                "user",
                "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation, focusing on the most recent messages.",
            ),
        ]
    )

    retriever_chain = create_history_aware_retriever(llm, retriever, prompt)
    return retriever_chain

    
def get_conversational_rag_chain(llm):
    retriever_chain = _get_context_retriever_chain(st.session_state.vector_db, llm)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                                """⚙️ PROMPT PADRÃO – GERAÇÃO INTERATIVA DO DOCUMENTO DE FORMALIZAÇÃO DE DEMANDA (DFD)

                (Versão institucional conforme modelo e fluxo do TJTO)

                🎯 Objetivo do Prompt

                Este prompt tem por finalidade conduzir a elaboração, em etapas interativas, do Documento de Formalização da Demanda (DFD), assegurando o cumprimento integral das diretrizes legais, administrativas e de padro... 
                
                [SEU PROMPT LONGO CONTINUA AQUI - NÃO FOI ALTERADO]
                
                ...DFD_[Unidade]_[Data].docx\n
                {context}""",
            ),
            MessagesPlaceholder(variable_name="messages"),
            ("user", "{input}"),
        ]
    )

    stuff_documents_chain = create_stuff_documents_chain(llm, prompt)

    return create_retrieval_chain(retriever_chain, stuff_documents_chain)


def stream_llm_rag_response(llm_stream, messages):
   
    response_message = ""
    conversation_rag_chain = get_conversational_rag_chain(llm_stream)

    
    for chunk in conversation_rag_chain.pick("answer").stream(
        {"messages": messages[:-1], "input": messages[-1].content}
    ):
        
        content = chunk.content if hasattr(chunk, "content") else chunk
        response_message += content
        yield chunk

    st.session_state.messages.append({"role": "assistant", "content": response_message})

