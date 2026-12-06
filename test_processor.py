
from document_processor import process_file

files = [
    "sample.pdf",
    "sample.docx",
    "sample.xlsx"
]

for file_path in files:

    print("\n================================")
    print("Processing:", file_path)
    print("================================")

    documents = process_file(file_path)

    print("Documents created:", len(documents))

    for index, document in enumerate(documents, start=1):
        print(f"\n--- Document {index} ---")
        print("Metadata:", document.metadata)
        print("Content:")
        print(document.page_content[:500])
