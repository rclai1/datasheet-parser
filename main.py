import os
import re
import json
import time
import base64
from io import BytesIO
from typing import Optional, Dict, Any, Type
import pandas as pd
import openpyxl
import pypdfium2 as pdfium
from pydantic import BaseModel, Field, create_model
from openai import OpenAI
from dotenv import load_dotenv

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, RapidOcrOptions

# Load environment variables from .env
load_dotenv()


# ---------------------------------------------------------------------------
# 1. Configuration (edit these paths for any component / datasheet)
# ---------------------------------------------------------------------------
PDF_PATH = "data/Panasonic_SVPF_16SVPF180M_20260625.pdf"
EXCEL_TEMPLATE_PATH = "data/9.1_Can Cap_AI reading_R1_20260629_test.xlsx"

SHEET_NAME = 0             # Sheet name (str) or 0-based index (int)
HEADER_ROW = 1             # 0-based row index containing the column headers
TARGET_PART_NUMBER = "16SVPF180M"  # Set to None to auto-detect from datasheet
VALIDATE_AGAINST_EXCEL = False     # Set True only when testing against row 0 as ground truth
OVERWRITE_DUPLICATE_PART = True    # If Part Number already exists in Excel, update its row

# Must use OpenRouter's author/model-slug format
MODEL_NAME = "google/gemini-3.8-flash"  # e.g., "openai/gpt-4o", "anthropic/claude-sonnet-4"


# ---------------------------------------------------------------------------
# 2. Dynamic Schema Builder (reads any Excel template headers)
# ---------------------------------------------------------------------------
def sanitize_field_name(col_name: str, index: int) -> str:
    """Turn any Excel column header into a safe, unique Python identifier."""
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", str(col_name)).strip("_").lower()
    if not clean or clean[0].isdigit():
        clean = f"col_{index}_{clean}"
    return f"f_{index}_{clean}"


def build_dynamic_schema(columns: list[str]) -> tuple[Type[BaseModel], Dict[str, str]]:
    """
    Dynamically creates a Pydantic model matching the exact columns of an Excel sheet.
    Returns (ModelClass, {field_name: original_excel_column_name}).
    """
    fields: Dict[str, Any] = {}
    field_to_col: Dict[str, str] = {}

    for idx, col in enumerate(columns):
        col_str = str(col).strip()
        field_name = sanitize_field_name(col_str, idx)
        field_to_col[field_name] = col_str
        fields[field_name] = (
            Optional[str],
            Field(
                default=None,
                description=(
                    f"Value for Excel column '{col_str}'. "
                    f"Match the unit requested in the column header if specified. "
                    f"Return null if not present in the datasheet."
                ),
            ),
        )

    DynamicSpecModel = create_model("DynamicComponentSpec", **fields)
    return DynamicSpecModel, field_to_col


# ---------------------------------------------------------------------------
# 3. Universal PDF Parser (Docling + Page 1 image for CAD drawings/logos)
# ---------------------------------------------------------------------------
def parse_pdf_to_markdown(pdf_path: str) -> str:
    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        ocr_options=RapidOcrOptions(backend="onnxruntime"),
    )
    # Use TableFormerMode.FAST for speed, or ACCURATE for complex multi-level tables
    pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    result = converter.convert(pdf_path)
    return result.document.export_to_markdown()


def render_page_to_base64(pdf_path: str, page_index: int = 0, scale: float = 1.5) -> str:
    """Render a PDF page to a base64-encoded PNG string using pypdfium2."""
    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[page_index]
    bitmap = page.render(scale=scale)
    pil_image = bitmap.to_pil()
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# 4. Universal OpenRouter Extraction (Strict JSON Schema + Vision + Retries)
# ---------------------------------------------------------------------------
def extract_specs(
    client: OpenAI,
    model_name: str,
    datasheet_md: str,
    page1_b64: str,
    schema_model: Type[BaseModel],
    field_to_col: Dict[str, str],
    part_number: Optional[str] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    part_instruction = (
        f"Target part number: '{part_number}'. Filter tables and rows specifically for this part."
        if part_number
        else "If multiple parts are listed in the datasheet, identify the primary part number from the context or filename."
    )

    columns_list = "\n".join(f"- {col}" for col in field_to_col.values())

    prompt = f"""You are a precise technical datasheet extraction assistant.
{part_instruction}

Extract the value for each of the following target fields from the datasheet Markdown and attached page 1 image below:
{columns_list}

Rules:
1. Unit conversion: Always convert values to match the unit specified in the field name (e.g., if the field asks for [μA] and the datasheet gives mA, multiply by 1000; if it asks for [mΩ] and the datasheet gives Ω, multiply by 1000).
2. Cross-referencing: When a specification table depends on a parameter (like rated voltage, case size, or temperature), look up the correct value using the target part's parameters.
3. Derived dimensions: If a field asks for a 'max' or 'min' dimension and the datasheet gives a nominal value plus a tolerance (e.g., L±2 or D+1.5max), compute it.
4. Formatting: Return clean, concise values without repeating the unit if the unit is already in the column header (e.g., return '6800' instead of '6800μF', return '2210' instead of '2210μA'). For numeric tolerance fields (e.g., diameter tolerance), omit words like 'max.' and leading '+' (e.g., return '1.5' instead of '+1.5 max.').
5. Missing data: Return null for any field that is NOT present in the datasheet (e.g., URLs, weights, or parameters belonging to other series). Never guess or hallucinate.
6. Concise standardization: Use short standard labels where applicable (e.g., "DC+Ripple" instead of "D.C. bias plus rated ripple current"). For temperature fields without a unit in the column header, return only the number (e.g., "105" instead of "105°C").
7. Drawing annotations: Check the attached page 1 image for mechanical drawing tolerances (e.g., diameter/height tolerances like "φD+1.5max." or "L±2") and manufacturer logos if they are missing from the Markdown text.

Datasheet Markdown:
{datasheet_md}
"""
    # Build strict JSON Schema for OpenRouter
    json_schema = schema_model.model_json_schema()
    json_schema["additionalProperties"] = False

    request_kwargs = dict(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{page1_b64}"
                        },
                    },
                ],
            }
        ],
        temperature=0,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "DynamicComponentSpec",
                "strict": True,
                "schema": json_schema,
            },
        },
        extra_body={
            "provider": {
                "require_parameters": True
            }
        },
    )

    for attempt in range(1, max_retries + 1):
        try:
            raw_resp = client.chat.completions.with_raw_response.create(**request_kwargs)
            completion = raw_resp.parse()
            parsed_dict = json.loads(completion.choices[0].message.content)
            return {field_to_col[k]: v for k, v in parsed_dict.items()}
        except json.JSONDecodeError as e:
            print(f"[WARN] Attempt {attempt}/{max_retries}: Non-JSON response from OpenRouter ({e}).")
            if attempt == max_retries:
                raise
            time.sleep(2 * attempt)
        except Exception as e:
            print(f"[WARN] Attempt {attempt}/{max_retries} failed: {e}")
            if attempt == max_retries:
                raise
            time.sleep(2 * attempt)


# ---------------------------------------------------------------------------
# 5. Append Row to Existing Excel (preserves formatting & prior rows)
# ---------------------------------------------------------------------------
def append_row_to_excel(
    excel_path: str,
    extracted: Dict[str, Any],
    columns: list[str],
    sheet_name: Any = 0,
    header_row: int = 1,
    overwrite_duplicate: bool = True,
) -> int:
    """
    Appends one extracted row to the existing Excel file while preserving
    all existing rows, sheets, and formatting.
    `header_row` is 0-based (matching pandas).
    Returns the 1-based Excel row number written.
    """
    wb = openpyxl.load_workbook(excel_path)
    ws = wb.worksheets[sheet_name] if isinstance(sheet_name, int) else wb[sheet_name]

    excel_header_row = header_row + 1  # openpyxl is 1-based

    # Map cleaned header text -> 1-based column index
    col_map = {}
    for col_idx in range(1, ws.max_column + 1):
        val = ws.cell(row=excel_header_row, column=col_idx).value
        if val is not None:
            col_map[str(val).strip()] = col_idx

    # Find the next empty row below the header
    next_row = excel_header_row + 1
    while any(
        ws.cell(row=next_row, column=c).value is not None
        for c in col_map.values()
    ):
        next_row += 1

    # Optionally overwrite existing row if Part Number already exists
    if overwrite_duplicate:
        part_col = col_map.get("Part Number")
        target_pn = extracted.get("Part Number")
        if part_col and target_pn:
            target_pn_norm = str(target_pn).strip()
            for r in range(excel_header_row + 1, ws.max_row + 1):
                existing = ws.cell(row=r, column=part_col).value
                if existing is not None and str(existing).strip() == target_pn_norm:
                    next_row = r
                    print(f"[INFO] Updating existing row {r} for part '{target_pn_norm}'.")
                    break

    # Write extracted values into matching columns
    for col_name in columns:
        col_idx = col_map.get(col_name)
        if col_idx is not None:
            ws.cell(row=next_row, column=col_idx, value=extracted.get(col_name))

    wb.save(excel_path)
    return next_row


# ---------------------------------------------------------------------------
# 6. Normalization & Optional Ground-Truth Validation
# ---------------------------------------------------------------------------
def normalize_val(val):
    if pd.isna(val) or val is None or str(val).strip() == "":
        return None
    s = str(val).strip()
    try:
        return float(s)
    except ValueError:
        return " ".join(s.split()).lower()


def validate_against_excel(extracted: Dict[str, Any], gt_row: Dict[str, Any]) -> None:
    matches = 0
    mismatches = []

    for col, gt_val in gt_row.items():
        ext_val = extracted.get(col)
        if normalize_val(ext_val) == normalize_val(gt_val):
            matches += 1
        else:
            mismatches.append((col, ext_val, gt_val))

    total = matches + len(mismatches)
    print(f"\nValidation Score: {matches}/{total} exact matches")
    if mismatches:
        print("\nMismatches (Column | Extracted | Ground Truth):")
        for col, ext_v, gt_v in mismatches:
            print(f"  - {col}: extracted={ext_v!r} | gt={gt_v!r}")


# ---------------------------------------------------------------------------
# 7. Run Pipeline
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found. Check your .env file.")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Read Excel headers dynamically
    df = pd.read_excel(EXCEL_TEMPLATE_PATH, sheet_name=SHEET_NAME, header=HEADER_ROW)
    columns = [str(c).strip() for c in df.columns]

    # Build dynamic Pydantic schema
    schema_model, field_to_col = build_dynamic_schema(columns)

    # Parse PDF
    print(f"Parsing {PDF_PATH} with Docling (do_ocr=True, onnxruntime)...")
    t0 = time.time()
    md_text = parse_pdf_to_markdown(PDF_PATH)
    page1_b64 = render_page_to_base64(PDF_PATH, page_index=0, scale=1.5)
    print(f"Docling + Page 1 render finished in {time.time() - t0:.2f}s")

    with open("parsed_datasheet.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    # Extract specs
    print(f"Extracting {len(columns)} fields with {MODEL_NAME} via OpenRouter...")
    t1 = time.time()
    extracted = extract_specs(
        client=client,
        model_name=MODEL_NAME,
        datasheet_md=md_text,
        page1_b64=page1_b64,
        schema_model=schema_model,
        field_to_col=field_to_col,
        part_number=TARGET_PART_NUMBER,
    )
    print(f"OpenRouter finished in {time.time() - t1:.2f}s")

    print("\nExtracted JSON:")
    print(json.dumps(extracted, indent=2, ensure_ascii=False))

    # Optional validation against ground truth (row 0)
    if VALIDATE_AGAINST_EXCEL and len(df) > 0:
        gt_row = {str(k).strip(): v for k, v in df.iloc[0].to_dict().items()}
        validate_against_excel(extracted, gt_row)

    # Append directly to the same Excel workbook
    written_row = append_row_to_excel(
        excel_path=EXCEL_TEMPLATE_PATH,
        extracted=extracted,
        columns=columns,
        sheet_name=SHEET_NAME,
        header_row=HEADER_ROW,
        overwrite_duplicate=OVERWRITE_DUPLICATE_PART,
    )
    print(f"\nSaved row {written_row} to {EXCEL_TEMPLATE_PATH}")