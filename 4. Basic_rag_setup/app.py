from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
# from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import streamlit as st
import os 
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
print(os.getenv('GROQ_API_KEY'))
os.environ['GROQ_API_KEY'] = os.getenv('GROQ_API_KEY')
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_PROJECT'] = os.getenv('LANGCHAIN_PROJECT')
os.environ["LANGCHAIN_TRACING_V2"] = "true"

llm=ChatGroq(model="llama-3.3-70b-versatile")

system_prompt='''
You are a financial advisor who answers user queries on the basis of the provided context.Only use the provided context as the basis of your answers.If something is not mentioned in the context, mention that clearly.\n\n Context:{context}
'''
prompt=ChatPromptTemplate.from_messages([
    ('system',system_prompt),
    ('human','{input}')
])

def create_vector_embeddings():
    if "vectors" not in st.session_state:
        directory_path=Path("knowledge")
        st.session_state.pdf_documents=[]
        st.session_state.docx_documents=[]
        for file_path in directory_path.iterdir():
            if file_path.is_file():
                if file_path.suffix==".pdf":
                    st.session_state.pdf_loader=PyMuPDFLoader(file_path,extract_tables='markdown')
                    st.session_state.pdf_load=st.session_state.pdf_loader.load()
                    st.session_state.pdf_documents.extend(st.session_state.pdf_load)
                else:
                    st.session_state.docx_loader=Docx2txtLoader(file_path)
                    st.session_state.docx_load=st.session_state.docx_loader.load()
                    st.session_state.docx_documents.extend(st.session_state.docx_load)
        #st.write(st.session_state.pdf_documents)
        #st.write(st.session_state.docx_documents)
        st.session_state.documents=st.session_state.pdf_documents + st.session_state.docx_documents
        st.write(st.session_state.documents)
        st.session_state.splitter=RecursiveCharacterTextSplitter(chunk_size=2500,chunk_overlap=400)
        st.session_state.final_docs=st.session_state.splitter.split_documents(st.session_state.documents)
        st.session_state.embeddings=HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")
        st.session_state.vectors=FAISS.from_documents(st.session_state.final_docs,st.session_state.embeddings)
        

query=st.text_input("What do you want to know?") 
create_vector_embeddings()
if query:
    qa_chain=create_stuff_documents_chain(llm,prompt)
    retriever=st.session_state.vectors.as_retriever(search_type="similarity", 
                                                    search_kwargs={"k": 5}
                                                    )
    retrieval_chain=create_retrieval_chain(retriever,qa_chain)
    response=retrieval_chain.invoke({'input':query})
    st.write(response['answer'])