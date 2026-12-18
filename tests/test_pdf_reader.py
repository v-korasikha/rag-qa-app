import unittest
from unittest.mock import Mock, patch

from rag_app.pdf_reader import extract_pdf_pages


class ExtractPdfPagesTests(unittest.TestCase):
    @patch("rag_app.pdf_reader.PdfReader")
    def test_extracts_text_for_each_page_and_handles_empty_pages(self, pdf_reader):
        pdf_reader.return_value.pages = [
            Mock(extract_text=Mock(return_value="First page text")),
            Mock(extract_text=Mock(return_value=None)),
        ]

        pages = extract_pdf_pages(b"example PDF bytes")

        self.assertEqual(pages, ["First page text", ""])


if __name__ == "__main__":
    unittest.main()
