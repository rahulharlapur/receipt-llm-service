from fastapi import FastAPI # pyright: ignore[reportMissingImports]
from pydantic import BaseModel
import requests
import json
from typing import Any
import re

app = FastAPI()

OLLAMA_URL = "http://localhost:11434/api/generate"

class ReceiptRequest(BaseModel):
    text: str


STOP_ITEM_MARKERS = (
    "SUBTOTAL",
    "TOTAL",
    "REWARDS",
    "SAVINGS",
    "EFT",
    "CHANGE",
    "GST",
    "DEBIT",
    "CREDIT",
    "AID",
    "TVR",
    "ARQC",
    "ATC",
    "APPROVED",
    "POINTS",
    "BALANCE",
    "CARD",
    "PURCHASE",
    "SAVED",
    "SPECIALS",
    "MERCH",
    "TERM ID",
    "POS",
    "T&CS",
    "TAX INVOICE",
    "VOUCHER",
    "DISCOUNT",
    "LESS",
    "AUTH",
    "THANK YOU",
    "TERMINAL",
    "THANK YOU FOR YOUR PURCHASE",
    "THANK YOU FOR YOUR SERVICE",
    "THANK YOU FOR YOUR SUPPORT",
    "THANK YOU FOR YOUR CUSTOMER SERVICE",
    "THANK YOU FOR YOUR FEEDBACK",
    "THANK YOU FOR YOUR TIME",
    "THANK YOU FOR YOUR PATIENCE",
    "THANK YOU FOR YOUR CONSIDERATION",
    "ANZ EFTPOS",
    "MASTERCARD",
    "VISA",
    "RECEIPT NO",
    "CUSTOMER COPY",
    "PUR AUD",
    "DISCOUNT GIVEN",
    "SCOUNT GIVEN",
)

STORE_BRAND_PATTERNS = (
    (r"\bwoolw[o0]rths\b|\bwoolvorths\b|\bwoolworths\b", "Woolworths"),
)

STORE_SLOGAN_PATTERNS = (
    r"fresh\s+food\s+people",
)

OCR_TOKEN_CORRECTIONS = {
    "woolvorths": "Woolworths",
    "woolvorth": "Woolworths",
    "woolworths": "Woolworths",
    "polnt": "Point",
    "menber": "member",
    "revards": "Rewards",
}


def normalize_item_name(name: str) -> str:
    name = re.sub(r"^[\W_]+", "", name)
    name = re.sub(r"^\d+\s+", "", name)
    name = re.sub(r"^[#*]+", "", name).strip()
    # OCR sometimes adds a leading category marker, e.g. HSunlight or WDishmatic.
    if len(name) > 2 and name[0].isupper() and name[1].isupper() and name[2].islower():
        name = name[1:]
    name = re.sub(r"\s+", " ", name).strip(" -")

    # Apply lightweight token-level fixes for frequent OCR mistakes.
    parts = name.split(" ")
    corrected: list[str] = []
    for part in parts:
        prefix = ""
        suffix = ""
        m1 = re.match(r"^[^A-Za-z0-9]+", part)
        if m1:
            prefix = m1.group(0)
        m2 = re.search(r"[^A-Za-z0-9]+$", part)
        if m2:
            suffix = m2.group(0)

        core = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", part)
        if not core:
            corrected.append(part)
            continue

        replacement = OCR_TOKEN_CORRECTIONS.get(core.lower())
        if replacement:
            corrected.append(f"{prefix}{replacement}{suffix}")
        else:
            corrected.append(part)

    return " ".join(corrected)


def canonical_item_key(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", " ", name).lower()
    tokens = [t for t in cleaned.split() if len(t) > 1 and not t.isdigit()]
    if len(tokens) > 1 and len(tokens[0]) == 2:
        tokens = tokens[1:]
    return " ".join(tokens)


def normalize_quantity(item_name: str, quantity: int) -> int:
    # Keep explicit quantities only when the item line contains a clear quantity marker.
    if re.search(r"\b\d+\s*(x|@)\s*\d", item_name, re.IGNORECASE):
        return max(1, quantity)
    return 1


def item_tokens(name: str) -> set[str]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) > 2]
    expanded: set[str] = set()
    for token in tokens:
        expanded.add(token)
        if len(token) > 5:
            expanded.add(token[1:])
    return expanded


def is_duplicate_by_similarity(name: str, price: float, merged: list[dict[str, Any]]) -> bool:
    new_tokens = item_tokens(name)
    if not new_tokens:
        return False

    for existing in merged:
        existing_price = float(existing.get("price", 0) or 0)
        if abs(existing_price - price) > 0.009:
            continue

        existing_tokens = item_tokens(str(existing.get("name", "")))
        overlap = len(new_tokens & existing_tokens)
        if overlap >= 2:
            return True

    return False


def extract_heuristic_items(cleaned_text: str) -> list[dict[str, Any]]:
    print('cleaned_text',cleaned_text)
    items: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for raw_line in cleaned_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        upper_line = line.upper()
        if any(marker in upper_line for marker in STOP_ITEM_MARKERS):
            continue

        price_tokens = re.findall(r"\d+[\.,]\d{2}", line)
        if not price_tokens:
            continue

        # Keep the right-most price as item price when OCR duplicates values (e.g. 12.00 12,00).
        price = float(price_tokens[-1].replace(",", "."))

        name_candidate = re.sub(r"\d+[\.,]\d{2}(?:\s+\d+[\.,]\d{2})*$", "", line).strip()
        name_candidate = normalize_item_name(name_candidate)
        upper_name = name_candidate.upper()

        if any(marker in upper_name for marker in STOP_ITEM_MARKERS):
            continue

        # Drop pure quantity/each helper lines such as "QTY 1 @ 69.00 EACH"
        # or their OCR-distorted variants, which are not actual product names.
        # Allow some noise like "1.@ 69.00" that OCR often produces.
        if re.search(r"\b\d.*@\s*\d", line, re.IGNORECASE):
            words = re.findall(r"[A-Za-z]+", name_candidate)
            long_words = [w for w in words if len(w) >= 4]
            helper_tokens = {"QTY", "QTY.", "EACH", "EA"}
            if not long_words or all(w.upper() in helper_tokens for w in long_words):
                continue

        if len(name_candidate) < 3:
            continue

        if sum(c.isalpha() for c in name_candidate) < 3:
            continue

        key = name_candidate.lower()
        if key in seen_names:
            continue

        seen_names.add(key)
        items.append({"name": name_candidate, "price": price, "quantity": 1})

    return items


def merge_items(model_items: list[dict[str, Any]], fallback_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for item in model_items:
        name = str(item.get("name", "")).strip()
        if not name:
            continue

        normalized_name = normalize_item_name(name)
        if not normalized_name:
            continue

        if any(marker in normalized_name.upper() for marker in STOP_ITEM_MARKERS):
            continue

        key = canonical_item_key(normalized_name)
        if not key:
            continue

        if key in seen_keys:
            continue

        quantity = normalize_quantity(normalized_name, int(item.get("quantity", 1) or 1))

        seen_keys.add(key)
        merged.append(
            {
                "name": normalized_name,
                "price": float(item.get("price", 0) or 0),
                "quantity": quantity,
            }
        )

    for item in fallback_items:
        name = item["name"]
        key = canonical_item_key(name)
        if not key:
            continue

        if key in seen_keys:
            continue

        if is_duplicate_by_similarity(name, float(item["price"]), merged):
            continue

        quantity = normalize_quantity(name, int(item.get("quantity", 1) or 1))

        seen_keys.add(key)
        merged.append({"name": name, "price": item["price"], "quantity": quantity})

    return merged


def is_non_product_line(name: str) -> bool:
    """Heuristically detect voucher / discount / payment lines that should not be treated as products."""
    upper = name.upper()

    keyword_markers = (
        "VOUCHER",
        "DISCOUNT",
        "DISCOUNT GIVEN",
        "SCOUNT GIVEN",
        "LESS",
        "SUBTOTAL",
        "TOTAL",
        "GST",
        "EFTPOS",
        "MASTERCARD",
        "VISA",
        "DEBIT",
        "CREDIT",
        "PUR AUD",
        "AUD ",
        "RECEIPT NO",
        "CUSTOMER COPY",
        "AUTH ",
        "APPROVED",
        "RRN",
        "TERMINAL",
        "THANK YOU",
    )

    return any(marker in upper for marker in keyword_markers)


def clean_ocr_text(text: str) -> str:
    # Remove lines that are mostly garbage
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        line = line.strip()

        # Skip empty lines
        if not line:
            continue

        # Skip lines with too many random capital letters
        if re.match(r"^[A-Z]{10,}$", line):
            continue

        # Remove weird quotes
        line = line.replace("“", "").replace("”", "")
        line = line.replace("$", "")

        # Normalize decimal commas often produced by OCR.
        line = re.sub(r"(\d),(\d{2})(?!\d)", r"\1.\2", line)

        # Fix very common OCR confusions inside alphabetic words (e.g. p1SCOUNT -> DISCOUNT-ish).
        line = re.sub(r"(?<=[A-Za-z])1(?=[A-Za-z])", "I", line)
        line = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", line)

        # Remove repeated leading marker chars, e.g. ") WOOLWORTHS" -> "WOOLWORTHS".
        line = re.sub(r"^[^A-Za-z0-9]+", "", line)

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def parse_model_json(output: str) -> dict[str, Any]:
    candidate = output.strip()
    match = re.search(r"\{[\s\S]*\}", output)
    if match:
        candidate = match.group(0)

    # Replace non-JSON total expressions (e.g. 19.90 + 9.90 = 29.80) with a single numeric value.
    def _fix_total_expression(m: re.Match[str]) -> str:
        expr = m.group(1)
        numbers = re.findall(r"\d+[\.,]\d{2}", expr)
        if not numbers:
            return '"extractedTotal": 0.0'
        # If the model writes an equation, take the last numeric token.
        value = numbers[-1].replace(",", ".")
        return f'"extractedTotal": {value}'

    candidate = re.sub(
        r'"extractedTotal"\s*:\s*([^\n\r,}]+(?:\s*[+\-=]\s*[^\n\r,}]+)*)',
        _fix_total_expression,
        candidate,
        flags=re.IGNORECASE,
    )

    # Repair trailing commas before } or ] in almost-JSON model responses.
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    return json.loads(candidate)


def extract_total_from_text(cleaned_text: str) -> float:
    exact_total: float | None = None

    for raw_line in cleaned_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        upper_line = line.upper()
        if "SUBTOTAL" in upper_line:
            continue
        if "TOTAL" not in upper_line:
            continue
        if any(token in upper_line for token in ("REWARDS", "SAVINGS", "INCLUDES GST")):
            continue

        amount_matches = re.findall(r"\d+[\.,]\d{2}", line)
        if not amount_matches:
            continue

        value = float(amount_matches[-1].replace(",", "."))
        if re.match(r"^TOTAL\b", upper_line):
            return value
        if exact_total is None:
            exact_total = value

    return exact_total if exact_total is not None else 0.0


def resolve_store_name(model_store_name: str, cleaned_text: str) -> str:
    lines = [line.strip() for line in cleaned_text.split("\n") if line.strip()]
    header_lines = lines[:10]

    for line in lines:
        for pattern, canonical in STORE_BRAND_PATTERNS:
            if re.search(pattern, line, re.IGNORECASE):
                return canonical

    model_name = (model_store_name or "").strip()
    if model_name:
        for pattern, canonical in STORE_BRAND_PATTERNS:
            if re.search(pattern, model_name, re.IGNORECASE):
                return canonical

        if not any(re.search(p, model_name, re.IGNORECASE) for p in STORE_SLOGAN_PATTERNS):
            return re.sub(r"\s+", " ", model_name)

    for line in header_lines:
        if any(re.search(p, line, re.IGNORECASE) for p in STORE_SLOGAN_PATTERNS):
            continue
        if re.search(r"\d", line):
            continue
        if len(re.findall(r"[A-Za-z]", line)) < 5:
            continue
        return line

    return model_name or "Unknown"

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/parse-receipt")
def parse_receipt(data: ReceiptRequest):
    cleaned_text = clean_ocr_text(data.text)
    fallback_items = extract_heuristic_items(cleaned_text)
    prompt = f"""
Extract receipt information from the text below.
Return strictly valid JSON only.

Format:
{{
  "storeName": string,
  "items": [
    {{ "name": string, "price": number, "quantity": number }}
  ],
  "extractedTotal": number
}}

Rules:
- The "quantity" field is mandatory and must always be present for every item.
- If quantity is explicitly mentioned (e.g., "2 x 4.50", "3 @ 2.00"), extract it.
- If weight appears (e.g., "450g", "0.734kg"), DO NOT treat it as quantity.
- For weighted items, quantity must be 1.
- If no quantity is mentioned, quantity must be 1.
- Do NOT omit the quantity field under any circumstance.
- Product names may start with OCR prefixes like H, W, or # (example: HSunlight, #Woolworths). Keep the product and ignore only the prefix noise.
- If a line has duplicate amounts like "12.00 12.00", treat it as one item with price 12.00.
- Ignore payment, savings, tax, rewards, EFT, and non-item lines.
- extractedTotal must be the final amount paid.
- Return valid JSON only.
- Do not include explanations.

Receipt text:
{cleaned_text}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False,
            "temperature": 0
        }
    )

    result = response.json()
    output = result.get("response", "")

    try:
        parsed = parse_model_json(output)
        model_items = parsed.get("items", [])
        merged_items = merge_items(model_items, fallback_items)
        merged_items = [item for item in merged_items if not is_non_product_line(str(item.get("name", "")))]
        parsed["items"] = merged_items
        parsed["storeName"] = resolve_store_name(str(parsed.get("storeName", "")), cleaned_text)
        parsed["extractedTotal"] = extract_total_from_text(cleaned_text) or float(parsed.get("extractedTotal", 0) or 0)
        return parsed
    except:
        return {
            "storeName": resolve_store_name("", cleaned_text),
            "items": fallback_items,
            "extractedTotal": extract_total_from_text(cleaned_text),
            "raw_output": output,
        }