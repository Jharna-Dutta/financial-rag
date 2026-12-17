"""
Step 2 of ingestion: work out what each document and page is about.

  per document: company name, financial year
  per page:     unit (lakhs, crore...), standalone or consolidated

These are rules and regular expressions, no LLM. They can fail, and when they
do the value is "unknown". Retrieval is written so that this is safe.
"""
import re
from collections import Counter

# 1 to 6 capitalised words followed by a legal suffix, e.g. "Waaree Energies Limited".
COMPANY_PATTERN = re.compile(
    r"\b((?:[A-Z][A-Za-z0-9&.'\-]*[ ]+){1,6}"
    r"(?:Limited|LIMITED|Ltd\.?|PLC|Plc|plc|Inc\.?|INC\.?|Corporation|Corp\.?|LLC))(?![A-Za-z])"
)
# Words that can get caught in front of a name: "Annual Report of <name>".
REPORT_OF = r"(?i)\b(?:report|statements?|members)\s+(?:of|to)\s+(?:the\s+)?(?:members\s+of\s+)?"
LEADING_WORD = r"^(?:The|Of|To|For|And|In|At|By|From|About)\s+"
LEGAL_WORDS = r"(?i)\b(private|pvt|public|limited|ltd|plc|inc|corporation|corp|llc)\b|[.&]"


def detect_company(pages):
    """The company is the name mentioned most, with the first pages counting for much more."""
    counts = Counter()
    display_name = {}

    for page in pages:
        number = page["page_number"]
        if number <= 3:
            weight = 40  # cover pages almost always name the reporting company
        elif number <= 10:
            weight = 3
        else:
            weight = 1  # later pages mention subsidiaries, auditors, banks...

        for match in COMPANY_PATTERN.findall(page["text"].replace(" | ", "\n")):
            name = " ".join(match.split())
            name = re.split(REPORT_OF, name)[-1]
            name = re.sub(LEADING_WORD, "", name, flags=re.I)
            if not re.sub(LEGAL_WORDS, "", name).strip():
                continue  # only a suffix was caught, like "Private Limited"

            key = name.lower().rstrip(".")  # so "ADANI ... LIMITED" and "Adani ... Limited" count together
            counts[key] += weight
            display_name.setdefault(key, name.title() if name.isupper() else name)

    if not counts:
        return "unknown"
    best = counts.most_common(1)[0][0]
    return display_name[best]


# Matches "year ended 31st March, 2018", "period ended March 31, 2024", etc.
PERIOD_END_PATTERN = re.compile(
    r"(?:year|period)\s+ended\s+(?:on\s+)?"
    r"(?:31(?:st)?\s+March,?|March\s+31(?:st)?,?|31(?:st)?\s+December,?|December\s+31(?:st)?,?)"
    r"\s*(20\d\d)", re.I
)


def detect_fiscal_year(pages, filename):
    counts = Counter()
    for page in pages:
        text = " ".join(page["text"].replace("|", " ").split())
        counts.update(int(year) for year in PERIOD_END_PATTERN.findall(text))

    if counts:
        # A report mentions two years a lot: its own year and the previous one
        # (for comparison). Of those two, the later one is the report's year.
        top_two = counts.most_common(2)
        highest_count = top_two[0][1]
        return max(year for year, count in top_two if count >= 0.4 * highest_count)

    # Fallback: look for something like "FY23" in the file name.
    match = re.search(r"FY\s*'?(\d{2,4})", filename, re.I)
    if match:
        year = int(match.group(1))
        return year if year > 100 else 2000 + year
    return "unknown"


UNITS = [
    ("lakhs", r"lakhs?|lacs?"),
    ("crore", r"crores?|\bcr\b"),
    ("million", r"millions?|\bmn\b"),
    ("billion", r"billions?|\bbn\b"),
    ("thousand", r"thousands?|'000"),
]


def detect_unit(text):
    """For example "INR lakhs" or "USD million"."""
    text = text.lower()
    for unit, words in UNITS:
        # Either a currency followed by the unit ("₹ in lakhs") or just "in lakhs".
        pattern = rf"(?:₹|rs\.?|inr|usd|us\$|\$|amounts?)\s*(?:\)|in|,|\s)*\s*(?:{words})|\bin\s+(?:{words})"
        if not re.search(pattern, text):
            continue

        if re.search(rf"(?:usd|us\$|\$)\s*(?:in\s+)?(?:{words})", text):
            currency = "USD"
        elif re.search(r"₹|\brs\b|inr", text):
            currency = "INR"
        else:
            currency = ""
        return f"{currency} {unit}".strip()
    return "unknown"


# Headings such as "Consolidated Balance Sheet" or "Notes to standalone financial statements".
SCOPE_PATTERN = re.compile(
    r"(consolidated|standalone)\s+(?:ind\s+as\s+)?(?:financial\s+statements?|balance\s+sheet|statement)|"
    r"(?:balance\s+sheet|statement)[^\n]{0,60}\b(consolidated|standalone)|"
    r"notes\s+[^\n]{0,40}\b(consolidated|standalone)", re.I
)


def detect_scope(text):
    # Only look near the top of the page, where the heading is.
    match = SCOPE_PATTERN.search(text[:900])
    if not match:
        return None
    found = next(group for group in match.groups() if group)
    return found.lower()
