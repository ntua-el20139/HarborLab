from pathlib import Path
from PyPDF2 import PdfReader, PdfWriter
from preprocessing import preprocess_pdf

def split_pdf_pages_and_halves(input_pdf, output_prefix="output"):
    # Read the PDF
    # processed_path = preprocess_pdf(input_pdf, workdir=Path(output_prefix))
    paths = []
    reader = PdfReader(input_pdf)

    for page_num, page in enumerate(reader.pages):
        width = page.mediabox.width
        height = page.mediabox.height

        # Top half
        top_writer = PdfWriter()
        page.mediabox.lower_left = [0, height/2]
        page.mediabox.upper_right = [width, height]
        top_writer.add_page(page)

        with open(f"{output_prefix}/page{page_num+1}_top.pdf", "wb") as f:
            top_writer.write(f)
        paths.append(f"{output_prefix}/page{page_num+1}_top.pdf")

        # Bottom half
        bottom_writer = PdfWriter()
        page.mediabox.lower_left = [0, 0]
        page.mediabox.upper_right = [width, height/2]
        bottom_writer.add_page(page)
        with open(f"{output_prefix}/page{page_num+1}_bottom.pdf", "wb") as f:
            bottom_writer.write(f)
        paths.append(f"{output_prefix}/page{page_num+1}_bottom.pdf")

    print("PDF has been split into halves successfully.")
    return paths



def split_pdf_pages(input_pdf, output_prefix="output"):
    # Run preprocessing step
    # processed_path = preprocess_pdf(input_pdf, workdir=Path(output_prefix))
    paths = []
    reader = PdfReader(input_pdf)

    # Loop through each page
    for page_num, page in enumerate(reader.pages, start=1):
        writer = PdfWriter()
        writer.add_page(page)

        output_path = f"{output_prefix}/page{page_num}.pdf"
        with open(output_path, "wb") as f:
            writer.write(f)

        paths.append(output_path)

    print("PDF has been split into individual pages successfully.")
    return paths