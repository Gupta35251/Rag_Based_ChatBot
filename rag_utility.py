import os 
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA



# loading the environment variables
load_dotenv()

# printing the working current directory
working_dir = os.path.dirname(os.path.abspath((__file__)))

# Loading the embedding model
embeddings = HuggingFaceEmbeddings()

# Loading the llm model
llm = ChatGroq(
    model = 'llama-3.1-8b-instant',
    temperature = 0
)

# Creating the vector database 
def process_document_to_chroma_db(file_path):
    loader = UnstructuredPDFLoader(f"{working_dir}/{file_path}")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 2000,
        chunk_overlap = 200
    )
    chunks = text_splitter.split_documents(documents)

    vectordb = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        persist_directory = f"{working_dir}/vector_database"
    )
    return 0

def question_answer(query):
    vector_db = Chroma(
        persist_directory = f"{working_dir}/vector_database",
        embedding_function = embeddings
    )

    retriever = vector_db.as_retriever()

    qa_retrieval = RetrievalQA.from_chain_type(
        llm = llm,
        retriever = retriever,
        chain_type = "stuff"
    )

    response = qa_retrieval.invoke({"query":query})
    answer = response["result"]

    return answer



