
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print("Total pages:", len(documents))

# 2. Create a text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)

# 3. Split the document into chunks
chunks = text_splitter.split_documents(documents)

# 4. Display the results
print("\nTotal chunks created:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print("Page:", chunk.metadata.get("page", 0) + 1)
    print("Content:", chunk.page_content)
    print("Characters:", len(chunk.page_content))
