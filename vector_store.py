
import shutil

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class VectorStoreManager:

    def __init__(self, persist_directory="./chroma_db"):

        self.persist_directory = persist_directory

        # Load the local embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Configure the text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        self.vector_store = None

    def create_vector_store(self, documents, reset=True):

        if not documents:
            raise ValueError("No documents provided.")

        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)

        print("Total chunks created:", len(chunks))

        # Remove old database when starting a fresh collection
        if reset:
            shutil.rmtree(
                self.persist_directory,
                ignore_errors=True
            )

        # Store chunks in ChromaDB
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

        print(
            "Total chunks stored:",
            self.vector_store._collection.count()
        )

        return self.vector_store

    def load_vector_store(self):

        self.vector_store = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )

        return self.vector_store

    def search(self, question, k=4):

        if self.vector_store is None:
            self.load_vector_store()

        return self.vector_store.similarity_search(
            question,
            k=k
        )
