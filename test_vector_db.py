import shutil
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Read the PDF directly using pypdf
reader = PdfReader("sample.pdf")

documents = []

for page_number, page in enumerate(reader.pages):
    text = page.extract_text() or ""

    document = Document(
        page_content=text,
        metadata={
            "source": "sample.pdf",
            "page": page_number
        }
    )

    documents.append(document)

print("Total pages:", len(documents))

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = text_splitter.split_documents(documents)

# 3. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("Chunks before storage:", len(chunks))

# Remove the old database before rebuilding
shutil.rmtree("./chroma_db", ignore_errors=True)

# 4. Store in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("\nDocuments stored successfully!")
print("Total chunks stored:", vector_store._collection.count())
