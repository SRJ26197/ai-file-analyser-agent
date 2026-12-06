
import os
import tempfile

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class VectorStoreManager:

    def __init__(self, persist_directory=None):

        # Use a writable temporary directory
        self.persist_directory = persist_directory or tempfile.mkdtemp(
            prefix="ai_file_analyser_"
        )

        os.makedirs(self.persist_directory, exist_ok=True)

        # Load embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        self.vector_store = None

    def create_vector_store(self, documents, reset=True):

        if not documents:
            raise ValueError("No documents provided.")

        chunks = self.text_splitter.split_documents(documents)

        print("Total chunks created:", len(chunks))

        # Each processing run gets a fresh directory.
        # No need to delete an existing database.

        os.makedirs(self.persist_directory, exist_ok=True)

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
