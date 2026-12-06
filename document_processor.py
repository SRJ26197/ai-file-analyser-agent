
from pathlib import Path

import pandas as pd
from pypdf import PdfReader
from docx import Document as WordDocument

from langchain_core.documents import Document


def process_pdf(file_path):
    """Extract text from each page of a PDF."""

    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": Path(file_path).name,
                        "file_type": "pdf",
                        "page": page_number
                    }
                )
            )

    return documents


def process_word(file_path):
    """Extract text from a Word document."""

    word_file = WordDocument(file_path)
    documents = []

    content = []

    # Extract paragraphs
    for paragraph in word_file.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    # Extract tables
    for table in word_file.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells
            )
            if row_text.strip():
                content.append(row_text)

    full_text = "\n".join(content)

    if full_text.strip():
        documents.append(
            Document(
                page_content=full_text,
                metadata={
                    "source": Path(file_path).name,
                    "file_type": "docx"
                }
            )
        )

    return documents


def process_excel(file_path):
    """Extract data from all sheets in an Excel workbook."""

    sheets = pd.read_excel(
        file_path,
        sheet_name=None
    )

    documents = []

    for sheet_name, dataframe in sheets.items():

        # Convert spreadsheet data into readable text
        text = dataframe.fillna("").to_string(index=False)

        if text.strip():
            documents.append(
                Document(
                    page_content=(
                        f"Sheet: {sheet_name}\n\n{text}"
                    ),
                    metadata={
                        "source": Path(file_path).name,
                        "file_type": "xlsx",
                        "sheet": sheet_name
                    }
                )
            )

    return documents


def process_file(file_path):
    """Identify file type and call the appropriate processor."""

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return process_pdf(file_path)

    elif extension == ".docx":
        return process_word(file_path)

    elif extension == ".xlsx":
        return process_excel(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
