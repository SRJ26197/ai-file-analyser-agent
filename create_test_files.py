
from docx import Document
from openpyxl import Workbook

# Create a sample Word document
word = Document()

word.add_heading("Project Alpha", level=1)
word.add_paragraph(
    "Project Alpha completed three successful releases."
)
word.add_paragraph(
    "The team introduced batch processing to handle large datasets."
)

word.save("sample.docx")


# Create a sample Excel workbook
workbook = Workbook()
sheet = workbook.active
sheet.title = "Project Details"

sheet.append(["Project", "Activity", "Status"])
sheet.append(["Alpha", "Document Analysis", "Completed"])
sheet.append(["Alpha", "Batch Processing", "Completed"])
sheet.append(["Alpha", "Performance Testing", "In Progress"])

workbook.save("sample.xlsx")

print("Sample Word and Excel files created successfully!")
