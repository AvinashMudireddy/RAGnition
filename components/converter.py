"""
Concrete converter: PDF → Markdown using opendataloader-pdf.

Swap this out by implementing BaseConverter for a different conversion backend.
"""

import glob
import os

import opendataloader_pdf

from ..base import BaseConverter


class OpenDataLoaderConverter(BaseConverter):
    """Converts PDFs to Markdown + JSON using opendataloader-pdf hybrid mode."""

    def __init__(
        self,
        hybrid_url: str = "http://localhost:5002",
        hybrid_mode: str = "full",
        timeout: str = "150000",
    ):
        self.hybrid_url = hybrid_url
        self.hybrid_mode = hybrid_mode
        self.timeout = timeout

    def convert(self, input_paths: list[str], output_dir: str = "output/") -> list[str]:
        """Convert PDFs and return list of generated .md file paths. Skips already-converted files."""
        os.makedirs(output_dir, exist_ok=True)

        # Filter out PDFs that already have a corresponding .md in output_dir
        to_convert = []
        for pdf_path in input_paths:
            base = os.path.splitext(os.path.basename(pdf_path))[0]
            md_path = os.path.join(output_dir, base + ".md")
            if os.path.exists(md_path):
                print(f"Skipped (already converted): {os.path.basename(pdf_path)}")
            else:
                to_convert.append(pdf_path)

        if to_convert:
            opendataloader_pdf.convert(
                input_path=to_convert,
                output_dir=output_dir,
                hybrid="docling-fast",
                format="json,markdown",
                hybrid_url=self.hybrid_url,
                hybrid_timeout=self.timeout,
                hybrid_fallback=True,
                hybrid_mode=self.hybrid_mode,
            )
            print(f"Converted {len(to_convert)} new PDF(s)")
        else:
            print("All PDFs already converted, nothing to do")

        # Return all markdown files (including previously converted)
        md_files = glob.glob(os.path.join(output_dir, "*.md"))
        print(f"Total: {len(md_files)} markdown files in {output_dir}")
        return md_files
