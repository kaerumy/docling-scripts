"""
Convert PDF documents to Markdown using Docling, with VLM-generated picture
descriptions.

This script uses the Docling document conversion pipeline with a Vision
Language Model (VLM) to generate detailed descriptions of images within
PDF files.
It monkey-patches the VLM engine to resize small images before sending them
to the model, ensuring the Qwen3.6-35B-A3B-MTP-GGUF model receives images
large enough to produce output.

Usage:
    python docling-to-md.py <source.pdf>          # embeds images (default)
    python docling-to-md.py --vlm <source.pdf>    # VLM descriptions
    python docling-to-md.py --disable-ocr <source.pdf>  # disable OCR
    python docling-to-md.py --output out.md <source.pdf>  # custom output path
    python docling-to-md.py --format json <source.pdf>   # JSON output
    python docling-to-md.py --verbose <source.pdf>       # progress output

Requirements (for --vlm):
    - A VLM endpoint running at http://10.8.0.210:13305
      (configurable via --vlm-url or DOCLING_VLM_URL env var)
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.datamodel.progress import (
    ConversionProgressEvent,
    ConversionProgressKind,
)
from docling_core.types.doc import DocItemLabel, ImageRefMode


def build_converter(
    use_vlm: bool = False,
    use_ocr: bool = True,
    vlm_url: str | None = None,
    table_mode: str = "accurate",
) -> DocumentConverter:
    # Table mode: accurate (default, slower) or fast
    table_mode_enum = TableFormerMode.ACCURATE if table_mode == "accurate" else TableFormerMode.FAST
    table_structure_options = TableStructureOptions(mode=table_mode_enum)

    if use_vlm:
        from typing import Iterable

        from PIL import Image

        from docling.datamodel.pipeline_options import (
            PictureDescriptionVlmEngineOptions,
        )
        from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions
        from docling.models.inference_engines.vlm import (
            VlmEngineInput,
            VlmEngineType,
        )
        from docling.models.stages.picture_description \
            import picture_description_vlm_engine_model as _pd_vlm_mod

        MIN_IMAGE_SIZE = 2048

        def _annotate_images_patched(
            self, images: Iterable[Image.Image]
        ) -> Iterable[str]:
            if self.engine is None:
                raise RuntimeError("Engine not initialized")

            prompt = self.options.prompt
            image_list = list(images)

            if not image_list:
                return

            try:
                gen_cfg = self.options.generation_config or {}
                temperature = gen_cfg.get("temperature", 0.2)
                max_new_tokens = gen_cfg.get("max_new_tokens", 500)

                resized_images = []
                for img in image_list:
                    original_size = img.size
                    if max(img.size) < MIN_IMAGE_SIZE:
                        scale = MIN_IMAGE_SIZE / max(img.size)
                        new_size = (int(img.width * scale), int(img.height * scale))
                        img = img.resize(new_size, Image.LANCZOS)
                        logging.info(
                            f"Resized image from {original_size} to {img.size}"
                        )
                    resized_images.append(img)

                engine_inputs = [
                    VlmEngineInput(
                        image=image,
                        prompt=prompt,
                        temperature=float(temperature),
                        max_new_tokens=int(max_new_tokens),
                    )
                    for image in resized_images
                ]

                outputs = self.engine.predict_batch(engine_inputs)

                for output in outputs:
                    description = output.text.strip()
                    yield description

            except Exception as e:
                logging.error(f"Error generating picture descriptions: {e}")
                for _ in image_list:
                    yield ""

        _pd_vlm_mod.PictureDescriptionVlmEngineModel._annotate_images = (
            _annotate_images_patched
        )

        # Use provided URL, fall back to env var, then default
        ENDPOINT_URL = vlm_url or os.environ.get(
            "DOCLING_VLM_URL", "http://10.8.0.210:13305/v1/chat/completions"
        )
        MODEL_NAME = "Qwen3.6-35B-A3B-MTP-GGUF"

        VL_PROMPT = (
            "Describe this image."
            "If there are charts, graphs or diagrams, explain what they show."
            "If there is text, transcribe it verbatim. "
        )

        engine_options = ApiVlmEngineOptions(
            engine_type=VlmEngineType.API,
            url=ENDPOINT_URL,
            params={"model": MODEL_NAME},
        )

        picture_description_options = (
            PictureDescriptionVlmEngineOptions.from_preset(
                "qwen",
                engine_options=engine_options,
                prompt=VL_PROMPT,
                generation_config={
                    "max_new_tokens": 2000,
                    "do_sample": True,
                    "temperature": 0.2,
                },
            )
        )

        pipeline_options = PdfPipelineOptions(
            generate_page_images=True,
            generate_picture_images=True,
            do_ocr=use_ocr,
            do_picture_description=True,
            picture_description_options=picture_description_options,
            enable_remote_services=True,
            table_structure_options=table_structure_options,
        )
    else:
        pipeline_options = PdfPipelineOptions(
            generate_page_images=True,
            generate_picture_images=True,
            do_ocr=use_ocr,
            do_picture_description=False,
            table_structure_options=table_structure_options,
        )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            ),
        }
    )


def make_progress_callback(verbose: bool):
    """Create a progress callback for verbose mode."""
    if not verbose:
        return None

    def callback(event: ConversionProgressEvent) -> None:
        if event.kind == ConversionProgressKind.PAGE_COMPLETED:
            # PageCompletedProgress has page_no, total_pages, completed_pages, success
            status = "✓" if event.success else "✗"
            print(
                f"[Progress] Page {event.page_no}/{event.total_pages} {status} "
                f"({event.completed_pages} completed)",
                file=sys.stderr,
            )
        elif event.kind == ConversionProgressKind.ENRICHMENT_PROGRESS:
            # EnrichmentProgress has step, label, completed_items, total_items
            print(
                f"[Progress] {event.label}: {event.completed_items}/{event.total_items}",
                file=sys.stderr,
            )
        elif event.kind == ConversionProgressKind.DOCUMENT_COMPLETED:
            # DocumentCompletedProgress has status
            print(f"[Progress] Document completed: {event.status}", file=sys.stderr)

    return callback


def main():
    parser = argparse.ArgumentParser(
        description="Convert PDF to Markdown using Docling."
    )
    parser.add_argument("source", help="Path to the source PDF file")
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="Use VLM to generate picture descriptions instead of embedding.",
    )
    parser.add_argument(
        "--vlm-url",
        help="VLM endpoint URL (overrides DOCLING_VLM_URL env var and default)",
    )
    parser.add_argument(
        "--disable-ocr",
        action="store_true",
        help="Disable OCR (enabled by default).",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="Convert only pages START-END (1-based), writing to <stem>_pSTART-END.md. "
        "Intended for chunked conversion of large PDFs under memory caps.",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output file path (default: next to source with .md extension)",
    )
    parser.add_argument(
        "--format",
        choices=["md", "json"],
        default="md",
        help="Output format: md (markdown) or json (preserves table geometry)",
    )
    parser.add_argument(
        "--table-mode",
        choices=["accurate", "fast"],
        default="accurate",
        help="Table structure mode: accurate (slower, better) or fast",
    )
    parser.add_argument(
        "--max-num-pages",
        type=int,
        help="Maximum number of pages to convert (fails if exceeded)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose progress output (enables INFO logging)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging level (default: WARNING)",
    )
    args = parser.parse_args()

    # Configure logging
    log_level = "INFO" if args.verbose else args.log_level
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(levelname)s: %(message)s",
    )

    # Expand user home directory in source path
    source = Path(args.source).expanduser()

    if args.verbose:
        logging.info(f"Source: {source}")
        logging.info(f"VLM: {args.vlm}")
        logging.info(f"OCR: {not args.disable_ocr}")
        logging.info(f"Table mode: {args.table_mode}")
        logging.info(f"Output format: {args.format}")

    # Determine output path
    if args.pages:
        try:
            start, end = (int(x) for x in args.pages.split("-"))
            if start < 1 or end < start:
                raise ValueError
        except ValueError:
            print(
                f"Error: --pages must be START-END with 1<=START<=END (got {args.pages!r})."
            )
            sys.exit(1)
        output = source.with_name(f"{source.stem}_p{start}-{end}.md")
    else:
        start = end = None
        output = source.with_suffix(".md")

    # Override output path if --output is provided
    if args.output:
        output = Path(args.output).expanduser()

    if not source.exists():
        print(f"Error: {source} not found.")
        sys.exit(1)

    use_ocr = not args.disable_ocr

    page_range = (start, end) if start else None
    page_kwargs = {"page_range": page_range} if page_range else {}

    # Add max_num_pages if provided
    if args.max_num_pages:
        page_kwargs["max_num_pages"] = args.max_num_pages
        if args.verbose:
            logging.info(f"Max pages: {args.max_num_pages}")

    # Create progress callback for verbose mode
    progress_callback = make_progress_callback(args.verbose)
    if progress_callback:
        page_kwargs["progress_callback"] = progress_callback

    if args.vlm:
        converter = build_converter(
            use_vlm=True, use_ocr=use_ocr, vlm_url=args.vlm_url, table_mode=args.table_mode
        )
        if args.verbose:
            logging.info("Starting VLM conversion...")
        result = converter.convert(source=str(source), **page_kwargs)
        doc = result.document

        if args.format == "json":
            md = json.dumps(doc.export_to_dict(), indent=2, ensure_ascii=False)
        else:
            for item, _level in doc.iterate_items():
                if item.label == DocItemLabel.PICTURE:
                    if item.meta and item.meta.description:
                        desc = item.meta.description.text.strip()
                        if desc:
                            print(f"[Picture] {desc}\n")
                        else:
                            print("[Picture] (VLM returned empty description)\n")
                    else:
                        print("[Picture] No description generated.\n")

            md = doc.export_to_markdown()
    else:
        converter = build_converter(
            use_vlm=False, use_ocr=use_ocr, table_mode=args.table_mode
        )
        if args.verbose:
            logging.info("Starting conversion...")
        result = converter.convert(source=str(source), **page_kwargs)
        doc = result.document

        if args.format == "json":
            md = json.dumps(doc.export_to_dict(), indent=2, ensure_ascii=False)
        else:
            md = doc.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)

    output.write_text(md, encoding="utf-8")
    print(f"Written to {output}")


if __name__ == "__main__":
    main()