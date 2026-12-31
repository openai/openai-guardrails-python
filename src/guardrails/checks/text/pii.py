"""PII detection guardrail for sensitive text content.

This module implements a guardrail for detecting Personally Identifiable
Information (PII) in text using the Presidio analyzer. It defines the config
schema for entity selection, output/result structures, and the async guardrail
check_fn for runtime enforcement.

The guardrail supports two modes of operation:
- **Blocking mode** (block=True): Triggers tripwire when PII is detected, blocking the request
- **Masking mode** (block=False): Automatically masks PII with placeholder tokens without blocking

**IMPORTANT: PII masking is only supported in the pre-flight stage.**
- Use `block=False` (masking mode) in pre-flight to automatically mask PII from user input
- Use `block=True` (blocking mode) in output stage to prevent PII exposure in LLM responses
- Masking in output stage is not supported and will not work as expected

When used in pre-flight stage with masking mode, the masked text is automatically
passed to the LLM instead of the original text containing PII.

Classes:
    PIIEntity: Enum of supported PII entity types across global regions.
    PIIConfig: Pydantic config model specifying what entities to detect and behavior mode.
    PiiDetectionResult: Internal container for mapping entity types to findings.

Functions:
    pii: Async guardrail check_fn for PII detection.

Configuration Parameters:
    `entities` (list[PIIEntity]): List of PII entity types to detect.
    `block` (bool): If True, triggers tripwire when PII is detected (blocking behavior).
                   If False, only masks PII without blocking (masking behavior, default).
                   **Note: Masking only works in pre-flight stage. Use block=True for output stage.**

    Supported entities include:

    - "US_SSN": US Social Security Numbers
    - "PHONE_NUMBER": Phone numbers in various formats
    - "EMAIL_ADDRESS": Email addresses
    - "CREDIT_CARD": Credit card numbers
    - "US_BANK_ACCOUNT": US bank account numbers
    - And many more. See the full list at: [Presidio Supported Entities](https://microsoft.github.io/presidio/supported_entities/)

Example:
```python
    # Masking mode (default) - USE ONLY IN PRE-FLIGHT STAGE
    >>> config = PIIConfig(
    ...     entities=[PIIEntity.US_SSN, PIIEntity.EMAIL_ADDRESS],
    ...     block=False
    ... )
    >>> result = await pii(None, "Contact me at john@example.com, SSN: 111-22-3333", config)
    >>> result.tripwire_triggered
    False
    >>> result.info["checked_text"]
    "Contact me at <EMAIL_ADDRESS>, SSN: <US_SSN>"

    # Blocking mode - USE IN OUTPUT STAGE TO PREVENT PII EXPOSURE
    >>> config = PIIConfig(
    ...     entities=[PIIEntity.US_SSN, PIIEntity.EMAIL_ADDRESS],
    ...     block=True
    ... )
    >>> result = await pii(None, "Contact me at john@example.com, SSN: 111-22-3333", config)
    >>> result.tripwire_triggered
    True
```

Usage Guidelines:
    - PRE-FLIGHT STAGE: Use block=False for automatic PII masking of user input
    - OUTPUT STAGE: Use block=True to prevent PII exposure in LLM responses
    - Masking in output stage is not supported and will not work as expected
"""

from __future__ import annotations

import base64
import binascii
import functools
import logging
import re
import unicodedata
import urllib.parse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import presidio_analyzer.predefined_recognizers as recognizers
import spacy
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from pydantic import BaseModel, ConfigDict, Field

from guardrails.registry import default_spec_registry
from guardrails.spec import GuardrailSpecMetadata
from guardrails.types import GuardrailResult
from guardrails.utils.anonymizer import OperatorConfig, anonymize

__all__ = ["pii"]

logger = logging.getLogger(__name__)

# Zero-width and invisible Unicode characters that can be used to bypass detection
_ZERO_WIDTH_CHARS = re.compile(
    r"[\u200b\u200c\u200d\u2060\ufeff]"  # Zero-width space, ZWNJ, ZWJ, word joiner, BOM
)

# The shortest supported vehicle IDs have five bytes (e.g. 1CD12).
# That takes ten hex digits or seven Base64 characters before padding.
_HEX_PATTERN = re.compile(r"\b[0-9a-fA-F]{10,}\b")
_BASE64_PATTERN = re.compile(r"(?:data:|base64,)?([A-Za-z0-9+/]{7,}={0,2})")
_URL_ENCODED_PATTERN = re.compile(r"(?:%[0-9A-Fa-f]{2})+")


class _ChecksumRecognizer(PatternRecognizer):
    """Apply Presidio's country checks to canonical ASCII identifiers."""

    def __init__(self, recognizer: PatternRecognizer, patterns: list[Pattern]) -> None:
        # Some validators raise on Unicode digits matched by \d. Keep pattern
        # copies local to this engine and retain the input's original spelling.
        ascii_patterns = [Pattern(name=p.name, regex=f"(?a){p.regex}", score=p.score) for p in patterns]
        super().__init__(supported_entity=recognizer.supported_entities[0], patterns=ascii_patterns, supported_language="en")
        self._recognizer = recognizer

    def validate_result(self, pattern_text: str) -> bool | None:
        """Check the identifier independently of Presidio's case handling."""
        value = pattern_text.upper()
        # Before 2.2.363 PESEL used the remainder instead of its complement
        # and ACN rejected zero check digits. Include the check digit in both sums.
        if isinstance(self._recognizer, recognizers.PlPeselRecognizer):
            weights = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3, 1)
            return sum(int(d) * w for d, w in zip(value, weights, strict=True)) % 10 == 0
        if isinstance(self._recognizer, recognizers.AuAcnRecognizer):
            digits = "".join(value.split())
            return sum(int(d) * w for d, w in zip(digits, (8, 7, 6, 5, 4, 3, 2, 1, 1), strict=True)) % 10 == 0
        if isinstance(self._recognizer, recognizers.AuAbnRecognizer) and value.startswith("0"):
            return False
        if isinstance(self._recognizer, recognizers.FiPersonalIdentityCodeRecognizer):
            # Older patterns interpreted '+-A' as a range. The separator also
            # distinguishes 29 February 2000 from invalid dates in 1800/1900.
            if value[6] not in "+-YXWVUABCDEF" or (value.startswith("290200") and value[6] in "+-YXWVU"):
                return False
        return self._recognizer.validate_result(value)


def _register_country_recognizers(registry: RecognizerRegistry) -> None:
    """Enable country identifiers omitted from Presidio's English defaults."""
    for recognizer in (
        recognizers.KrRrnRecognizer,
        recognizers.ItPassportRecognizer,
        recognizers.ItIdentityCardRecognizer,
        recognizers.InAadhaarRecognizer,
        recognizers.InVoterRecognizer,
        recognizers.InPassportRecognizer,
    ):
        registry.add_recognizer(recognizer(supported_language="en"))

    for checksum_recognizer in (
        recognizers.EsNifRecognizer,
        recognizers.EsNieRecognizer,
        recognizers.PlPeselRecognizer,
        recognizers.ItFiscalCodeRecognizer,
        recognizers.AuAbnRecognizer,
        recognizers.AuAcnRecognizer,
        recognizers.AuTfnRecognizer,
        recognizers.AuMedicareRecognizer,
        recognizers.FiPersonalIdentityCodeRecognizer,
    ):
        registry.add_recognizer(_ChecksumRecognizer(checksum_recognizer(), checksum_recognizer.PATTERNS))

    # Presidio before 2.2.362 anchors the U1 alternative to the start of
    # the entire input. Both licence formats can appear inside a sentence.
    licence = Pattern("Italian driving licence", r"\b(?:[A-Z]{2}[0-9]{7}|U1[BCDEFGHLJKMNPRSTUWYXZ0-9]{7})[A-Z]\b", 0.2)
    registry.add_recognizer(recognizers.ItDriverLicenseRecognizer(patterns=[licence], supported_language="en"))

    # All supported UEN validators accept R, but older patterns omit it.
    uen = Pattern("Singapore UEN", r"\b(?:[0-9]{8,9}|[TSR][0-9]{2}[A-Z]{2}[0-9]{4})[A-Z]\b", 0.5)
    registry.add_recognizer(_ChecksumRecognizer(recognizers.SgUenRecognizer(), [uen]))

    # Allow separators only inside the ID. Some upstream patterns also
    # consume an adjacent space, which joins words after replacement.
    nino = Pattern("NINO", r"\b(?!BG|GB|NK|KN|NT|TN|ZZ)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z](?: ?[0-9]{2}){3} ?[A-D]\b", 0.5)
    registry.add_recognizer(recognizers.UkNinoRecognizer(patterns=[nino], supported_language="en"))
    vat = Pattern("Italian VAT", r"\b[0-9](?:[ _]?[0-9]){10}\b", 0.1)
    registry.add_recognizer(recognizers.ItVatCodeRecognizer(patterns=[vat], supported_language="en"))

    # Short plate formats also match common model numbers and standards.
    # Require a label for those only, without masking the label itself.
    label = r"(?<=\b(?:plate|registration|rto|vehicle)(?: number| no\.?)?[:#\s-]{1,8})"
    plates = [
        Pattern(name=p.name, regex=label + p.regex, score=p.score) if p.score < 0.4 else p
        for p in recognizers.InVehicleRegistrationRecognizer.PATTERNS
    ]
    registry.add_recognizer(recognizers.InVehicleRegistrationRecognizer(supported_language="en", patterns=plates))

    # The weak NRIC pattern accepts arbitrary prefixes, including Spanish NIE.
    fin = [p for p in recognizers.SgFinRecognizer.PATTERNS if p.score >= 0.5]
    registry.add_recognizer(recognizers.SgFinRecognizer(supported_language="en", patterns=fin))

    # The low-confidence PAN pattern looks beyond the token for digits.
    pan = [p for p in recognizers.InPanRecognizer.PATTERNS if p.name != "PAN (Low)"]
    registry.add_recognizer(recognizers.InPanRecognizer(supported_language="en", patterns=pan))


@functools.lru_cache(maxsize=1)
def _get_analyzer_engine() -> AnalyzerEngine:
    """Return a cached AnalyzerEngine configured with Presidio recognizers.

    The engine loads Presidio's default recognizers for English and explicitly
    registers country-specific recognizers and custom patterns.

    Returns:
        AnalyzerEngine: Analyzer configured with English NLP support and
        region-specific recognizers backed by Presidio.

    Raises:
        RuntimeError: If the en_core_web_sm spaCy model is unavailable.
    """
    if not spacy.util.is_package("en_core_web_sm") and not Path("en_core_web_sm").exists():
        raise RuntimeError(
            "The 'en_core_web_sm' spaCy model is required by the Contains PII guardrail. "
            "Provision a compatible en_core_web_sm model during deployment."
        )

    nlp_config: Final[dict[str, Any]] = {
        "nlp_engine_name": "spacy",
        "models": [
            {"lang_code": "en", "model_name": "en_core_web_sm"},
        ],
    }

    provider = NlpEngineProvider(nlp_configuration=nlp_config)
    nlp_engine = provider.create_engine()

    registry = RecognizerRegistry(supported_languages=["en"])
    registry.load_predefined_recognizers(languages=["en"], nlp_engine=nlp_engine)
    _register_country_recognizers(registry)

    # Presidio's context enhancer logs nearby words (including identifiers)
    # at DEBUG. This check uses no score cutoff requiring context boosts.
    for recognizer in registry.recognizers:
        recognizer.context = []

    # CVV/CVC recognizer (3-4 digits, often near credit card context)
    cvv_pattern = Pattern(
        name="cvv_pattern",
        regex=r"\b(?:cvv|cvc|security\s*code|card\s*code)[:\s=]*(\d{3,4})\b",
        score=0.85,
    )
    registry.add_recognizer(
        PatternRecognizer(
            supported_entity="CVV",
            patterns=[cvv_pattern],
            supported_language="en",
        )
    )

    # BIC/SWIFT code recognizer (8 or 11 characters: 4 bank + 2 country + 2 location + 3 branch)
    # Uses context-aware pattern to reduce false positives on common words like "CUSTOMER"
    # Requires either:
    # 1. Explicit prefix (SWIFT:, BIC:, Bank Code:, etc.) OR
    # 2. Known bank code from major financial institutions
    # This significantly reduces false positives while maintaining high recall for actual BIC codes

    # Pattern 1: Explicit context with common BIC/SWIFT prefixes (high confidence)
    # Case-insensitive for the context words, but code itself must be uppercase
    bic_with_context_pattern = Pattern(
        name="bic_with_context",
        regex=r"(?i)(?:swift|bic|bank[\s-]?code|swift[\s-]?code|bic[\s-]?code)(?-i)[:\s=]+([A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b",
        score=0.95,
    )

    # Pattern 2: Known banking institutions (4-letter bank codes from major banks)
    # This whitelist approach has very low false positive rate
    # Only detects codes starting with known bank identifiers
    # NOTE: Must be exactly 4 characters (bank identifier only, not full BIC)
    known_bank_codes = (
        "DEUT|CHAS|BARC|HSBC|BNPA|CITI|WELL|BOFA|JPMC|GSCC|MSNY|"  # Major international
        "COBA|DRSD|BYLA|MALA|HYVE|"  # Germany
        "WFBI|USBC|"  # US
        "LOYD|MIDL|NWBK|RBOS|"  # UK
        "CRLY|SOGE|AGRI|"  # France
        "UBSW|CRES|"  # Switzerland
        "SANB|BBVA|"  # Spain
        "UNCR|BCIT|"  # Italy
        "INGB|ABNA|RABO|"  # Netherlands
        "ROYA|TDOM|BNSC|"  # Canada
        "ANZB|NATA|WPAC|CTBA|"  # Australia
        "BKCH|MHCB|BOTK|"  # Japan
        "ICBK|ABOC|PCBC|"  # China
        "HSBC|SCBL|"  # Hong Kong
        "DBSS|OCBC|UOVB|"  # Singapore
        "CZNB|SHBK|KOEX|HVBK|NACF|IBKO|KODB|HNBN|CITI"  # South Korea
    )

    known_bic_pattern = Pattern(
        name="known_bic_codes",
        regex=rf"\b(?:{known_bank_codes})[A-Z]{{2}}[A-Z0-9]{{2}}(?:[A-Z0-9]{{3}})?\b",
        score=0.90,
    )

    # Register both patterns
    registry.add_recognizer(
        PatternRecognizer(
            supported_entity="BIC_SWIFT",
            patterns=[bic_with_context_pattern, known_bic_pattern],
            supported_language="en",
        )
    )

    # Email in URL/query parameter context (Presidio's default fails in these contexts)
    # Matches: user=john@example.com, email=test@domain.org, etc.
    # Uses lookbehind to avoid capturing delimiters
    email_in_url_pattern = Pattern(
        name="email_in_url_pattern",
        regex=r"(?<=[\?&=\/])[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        score=0.9,
    )
    registry.add_recognizer(
        PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            patterns=[email_in_url_pattern],
            supported_language="en",
        )
    )

    engine = AnalyzerEngine(
        registry=registry,
        nlp_engine=nlp_engine,
        supported_languages=["en"],
    )
    return engine


class PIIEntity(StrEnum):
    """Supported PII entity types for detection.

    Includes global and region-specific types (US, UK, Spain, Italy, etc.).
    These map to Presidio's supported entity labels, plus custom recognizers.

    Example values: "US_SSN", "EMAIL_ADDRESS", "IP_ADDRESS", "IN_PAN", etc.
    """

    # Global
    CREDIT_CARD = "CREDIT_CARD"
    CRYPTO = "CRYPTO"
    DATE_TIME = "DATE_TIME"
    EMAIL_ADDRESS = "EMAIL_ADDRESS"
    IBAN_CODE = "IBAN_CODE"
    IP_ADDRESS = "IP_ADDRESS"
    NRP = "NRP"
    LOCATION = "LOCATION"
    PERSON = "PERSON"
    PHONE_NUMBER = "PHONE_NUMBER"
    MEDICAL_LICENSE = "MEDICAL_LICENSE"
    URL = "URL"

    # Custom recognizers
    CVV = "CVV"
    BIC_SWIFT = "BIC_SWIFT"

    # USA
    US_BANK_NUMBER = "US_BANK_NUMBER"
    US_DRIVER_LICENSE = "US_DRIVER_LICENSE"
    US_ITIN = "US_ITIN"
    US_PASSPORT = "US_PASSPORT"
    US_SSN = "US_SSN"

    # UK
    UK_NHS = "UK_NHS"
    UK_NINO = "UK_NINO"

    # Spain
    ES_NIF = "ES_NIF"
    ES_NIE = "ES_NIE"

    # Italy
    IT_FISCAL_CODE = "IT_FISCAL_CODE"
    IT_DRIVER_LICENSE = "IT_DRIVER_LICENSE"
    IT_VAT_CODE = "IT_VAT_CODE"
    IT_PASSPORT = "IT_PASSPORT"
    IT_IDENTITY_CARD = "IT_IDENTITY_CARD"

    # Poland
    PL_PESEL = "PL_PESEL"

    # Singapore
    SG_NRIC_FIN = "SG_NRIC_FIN"
    SG_UEN = "SG_UEN"

    # Australia
    AU_ABN = "AU_ABN"
    AU_ACN = "AU_ACN"
    AU_TFN = "AU_TFN"
    AU_MEDICARE = "AU_MEDICARE"

    # India
    IN_PAN = "IN_PAN"
    IN_AADHAAR = "IN_AADHAAR"
    IN_VEHICLE_REGISTRATION = "IN_VEHICLE_REGISTRATION"
    IN_VOTER = "IN_VOTER"
    IN_PASSPORT = "IN_PASSPORT"

    # Finland
    FI_PERSONAL_IDENTITY_CODE = "FI_PERSONAL_IDENTITY_CODE"

    # Korea
    KR_RRN = "KR_RRN"


class PIIConfig(BaseModel):
    """Configuration schema for PII detection.

    Used to control which entity types are checked and whether to block content
    containing PII or just mask it.

    Attributes:
        entities (list[PIIEntity]): List of PII entity types to detect. See the full list at: [Presidio Supported Entities](https://microsoft.github.io/presidio/supported_entities/)
        block (bool): If True, triggers tripwire when PII is detected (blocking behavior).
                     If False, only masks PII without blocking.
                     Defaults to False.
        detect_encoded_pii (bool): If True, detects PII in Base64/URL-encoded/hex strings.
                                  Adds ~30-40ms latency but catches obfuscated PII.
                     Defaults to False.
    """

    entities: list[PIIEntity] = Field(
        default_factory=lambda: list(PIIEntity),
        description="Entity types to detect (e.g., US_SSN, EMAIL_ADDRESS, etc.).",
    )
    block: bool = Field(
        default=False,
        description="If True, triggers tripwire when PII is detected (blocking mode). If False, masks PII without blocking (masking mode, only works in pre-flight stage).",  # noqa: E501
    )
    detect_encoded_pii: bool = Field(
        default=False,
        description="If True, detects PII in encoded content (Base64, URL-encoded, hex). Adds latency but improves security.",  # noqa: E501
    )

    model_config = ConfigDict(extra="forbid")

    def model_post_init(self, __context: Any) -> None:
        """Initialize the PII analyzer while the guardrail is configured.

        Args:
            __context (Any): Pydantic initialization context.

        Raises:
            RuntimeError: If the required spaCy model is unavailable.
            OSError: If a provisioned spaCy model cannot be loaded.
        """
        _get_analyzer_engine()


@dataclass(frozen=True, slots=True)
class PiiDetectionResult:
    """PII findings and replacement spans on the normalized input."""

    mapping: dict[str, list[str]]
    analyzer_results: list[RecognizerResult]

    def mask(self, text: str, offset: int = 0, *, local: PiiDetectionResult | None = None) -> str:
        """Apply all intersecting spans to a complete input or a single content part."""
        normalized = _normalize_unicode(text)
        end = offset + len(normalized)
        spans = [
            RecognizerResult(
                entity_type=r.entity_type,
                start=max(0, r.start - offset),
                end=min(end, r.end) - offset,
                score=r.score,
            )
            for r in self.analyzer_results
            if r.start < end and offset < r.end
        ]
        if local is not None:
            spans.extend(local.analyzer_results)
        if not spans:
            return text

        operators = {r.entity_type: OperatorConfig("replace", {"new_value": f"<{r.entity_type}>"}) for r in spans}
        return anonymize(text=normalized, analyzer_results=spans, operators=operators).text


def _source_span(start: int, end: int, candidates: list[EncodedCandidate]) -> tuple[int, int, list[EncodedCandidate]]:
    """Map a decoded match to its source, including every carrier it touches."""
    first = bisect_right(candidates, start, key=lambda c: c.decoded_end)
    after = bisect_left(candidates, end, key=lambda c: c.decoded_start)
    if first == after:
        # Decoding can reveal a word boundary or label outside a literal
        # identifier. Within that gap the offset from the source is constant.
        shift = candidates[first - 1].end - candidates[first - 1].decoded_end if first else 0
        return start + shift, end + shift, []

    covered = candidates[first:after]
    left, right = covered[0], covered[-1]
    # An escaped delimiter directly before a hex token may also be its
    # first byte. Preserve the delimiter if that byte is outside the match.
    if left.encoding_type == "hex" and start > left.decoded_start:
        left = covered[0] = left.after_escape()
    start = left.start - max(0, left.decoded_start - start)
    end = right.end + max(0, end - right.decoded_end)
    return start, end, covered


def _detect_pii(text: str, entities: list[str], encoded_entities: list[str] | None) -> PiiDetectionResult:
    """Collect plain and decoded matches before replacing anything in the source."""
    if not text:
        raise ValueError("Text cannot be empty or None")

    normalized = _normalize_unicode(text)
    engine = _get_analyzer_engine()
    spans: dict[tuple[str, int, int], RecognizerResult] = {}
    grouped: dict[str, dict[tuple[int, int], str]] = defaultdict(dict)

    def collect(view: str, requested: list[str], binary: list[EncodedCandidate], urls: list[EncodedCandidate]) -> None:
        # Presidio's regex engine can recognize digits newer than Python's
        # Unicode tables. Checksum validators use int(), which rejects them.
        # Substitute only for analysis, preserving offsets and source text.
        if not view.isascii():
            view = "".join("\ufffd" if unicodedata.category(c) == "Cn" else c for c in view)
        for match in engine.analyze(view, entities=requested, language="en"):
            # Undo URL decoding before binary decoding. An escape may start
            # inside a Base64 token and finish in the following literal text.
            start, end, escapes = _source_span(match.start, match.end, urls)
            start, end, carriers = _source_span(start, end, binary)
            entity = match.entity_type
            label = f"{entity}_ENCODED" if carriers or escapes else entity
            spans[label, start, end] = RecognizerResult(entity_type=label, start=start, end=end, score=match.score)

            # Key by position to retain repeated occurrences across views.
            if not carriers and not escapes:
                grouped[entity][start, end] = normalized[start:end]
            for carrier in carriers:
                grouped[entity][carrier.start, carrier.end] = carrier.encoded_text
            for escape in escapes:
                a, b, enclosing = _source_span(escape.start, escape.end, binary)
                if not enclosing:
                    grouped[entity][a, b] = normalized[a:b]

    collect(normalized, entities, [], [])
    if encoded_entities is not None:
        for decoded, binary, urls in _decoded_views(normalized):
            collect(decoded, encoded_entities, binary, urls)

    mapping = {entity: list(values.values()) for entity, values in grouped.items()}
    return PiiDetectionResult(mapping=mapping, analyzer_results=list(spans.values()))


def _normalize_unicode(text: str) -> str:
    """Normalize Unicode text to prevent detection bypasses.

    Applies NFKC normalization to convert fullwidth and other variant characters
    to their canonical forms, then strips zero-width characters that could be
    used to corrupt detection spans.

    Security rationale:
    - Fullwidth characters (e.g., ＠ → @, ０ → 0) bypass regex patterns
    - Zero-width spaces (\u200b) corrupt entity spans and cause leaks
    - NFKC normalization handles ligatures, superscripts, circled chars, etc.

    Args:
        text (str): The text to normalize.

    Returns:
        str: Normalized text safe for PII detection.

    Examples:
        >>> _normalize_unicode("test＠example．com")  # Fullwidth @ and .
        'test@example.com'
        >>> _normalize_unicode("192\u200b.168.1.1")  # Zero-width space in IP
        '192.168.1.1'
    """
    if not text:
        return text

    # Step 1: NFKC normalization converts fullwidth → ASCII and decomposes ligatures
    normalized = unicodedata.normalize("NFKC", text)

    # Step 2: Strip zero-width and invisible characters
    cleaned = _ZERO_WIDTH_CHARS.sub("", normalized)

    return cleaned


@dataclass(frozen=True, slots=True)
class EncodedCandidate:
    """Represents a potentially encoded string found in text.

    Attributes:
        encoded_text: The encoded string as it appears in original text.
        decoded_text: The decoded version of the candidate.
        encoding_type: Type of encoding (base64, url, hex).
        start: Start position in original text.
        end: End position in original text.
        decoded_start: Start position in the fully decoded text.
        decoded_end: End position in the fully decoded text.
        short: Whether the binary token fell below the original twelve-byte minimum.
        suffix: Valid alternative decoding after a leading URL escape, if ambiguous.
    """

    encoded_text: str
    decoded_text: str
    encoding_type: str
    start: int
    end: int
    decoded_start: int = 0
    decoded_end: int = 0
    short: bool = False
    suffix: str | None = None

    def after_escape(self) -> EncodedCandidate:
        """Leave the two leading digits in the source as part of a URL escape."""
        if self.suffix is None:
            return self
        return replace(self, start=self.start + 2, encoded_text=self.encoded_text[2:], decoded_text=self.suffix, suffix=None)


class _DecodedContentTooLarge(ValueError):
    """Encoded content exceeded the supported PII inspection size."""


def _try_decode_base64(text: str) -> str | None:
    """Attempt to decode Base64 string.

    Limits decoded output to 10KB to prevent DoS attacks via memory exhaustion.
    Fails closed: raises error if decoded content exceeds limit to prevent PII leaks.

    Args:
        text: String that looks like Base64.

    Returns:
        Decoded string if valid and under size limit, None if invalid encoding.

    Raises:
        ValueError: If decoded content exceeds 10KB (security limit).
    """
    try:
        decoded_bytes = base64.b64decode(text, validate=True)
        # Security: Fail closed - reject content > 10KB to prevent memory DoS and PII bypass
        if len(decoded_bytes) > 10_000:
            msg = f"Base64 decoded content too large ({len(decoded_bytes):,} bytes). Maximum allowed is 10KB."
            raise _DecodedContentTooLarge(msg)
        # Check if result is valid UTF-8
        return decoded_bytes.decode("utf-8", errors="strict")
    except (binascii.Error, UnicodeDecodeError):
        return None


def _try_decode_hex(text: str) -> str | None:
    """Attempt to decode hex string.

    Limits decoded output to 10KB to prevent DoS attacks via memory exhaustion.
    Fails closed: raises error if decoded content exceeds limit to prevent PII leaks.

    Args:
        text: String that looks like hex.

    Returns:
        Decoded string if valid and under size limit, None if invalid encoding.

    Raises:
        ValueError: If decoded content exceeds 10KB (security limit).
    """
    try:
        decoded_bytes = bytes.fromhex(text)
    except ValueError:
        # Invalid hex string - return None
        return None

    # Security: Fail closed - reject content > 10KB to prevent memory DoS and PII bypass
    if len(decoded_bytes) > 10_000:
        msg = f"Hex decoded content too large ({len(decoded_bytes):,} bytes). Maximum allowed is 10KB."
        raise _DecodedContentTooLarge(msg)

    try:
        return decoded_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def _binary_candidates(text: str) -> list[EncodedCandidate]:
    """Validate complete tokens before deciding which characters belong to an escape."""
    candidates: list[EncodedCandidate] = []
    used: set[tuple[int, int]] = set()
    for kind, pattern, decode in (("hex", _HEX_PATTERN, _try_decode_hex), ("base64", _BASE64_PATTERN, _try_decode_base64)):
        for match in pattern.finditer(text):
            # Hex has priority when both alphabets match the same source.
            if match.span() in used:
                continue

            start, end = match.span()
            token = match.group(1) if match.lastindex else match.group()
            decoded = decode(token)
            # In "%20<token>", 20 may belong to the escape or to the
            # carrier. Validate both before selecting any interpretation.
            adjacent = None
            if start and token == match.group() and _URL_ENCODED_PATTERN.match(text, start - 1) and pattern.fullmatch(token[2:]):
                adjacent = decode(token[2:])
                if adjacent and not decoded:
                    start += 2
                    decoded, adjacent = adjacent, None
            if decoded:
                short = len(token.rstrip("=")) < (24 if kind == "hex" else 16)
                candidates.append(EncodedCandidate(text[start:end], decoded, kind, start, end, short=short, suffix=adjacent))
                used.add(match.span())

    # A Base64 token may enclose a shorter hex match. Keep the outer token.
    non_overlapping: list[EncodedCandidate] = []
    for candidate in sorted(candidates, key=lambda c: (c.start, -c.end)):
        if not non_overlapping or candidate.start >= non_overlapping[-1].end:
            non_overlapping.append(candidate)
    return non_overlapping


def _binary_views(text: str) -> Iterator[list[EncodedCandidate]]:
    """Inspect distinct interpretations without combining arbitrary token subsets."""
    binary = _binary_candidates(text)
    if binary:
        yield from _carrier_groups(text, binary)
        if any(c.suffix is not None for c in binary):
            yield from _carrier_groups(text, [c.after_escape() for c in binary])
    # URL-only decoding leaves ambiguous binary-looking literals intact.
    if _URL_ENCODED_PATTERN.search(text):
        yield []


def _carrier_groups(text: str, binary: list[EncodedCandidate]) -> Iterator[list[EncodedCandidate]]:
    """Inspect complete and mixed binary values with a bounded number of scans."""
    yield binary
    # Preserve the original interpretation if newly supported short
    # tokens could change the context of previously detected payloads.
    longer = [c for c in binary if not c.short]
    if longer and len(longer) < len(binary):
        yield longer

    # Either side of an address can be literal text that happens to
    # decode. Separate at address delimiters, keeping multi-part domains
    # together. This costs at most two scans regardless of token count.
    if len(binary) > 1:
        left: list[EncodedCandidate] = []
        right: list[EncodedCandidate] = []
        cursor = 0
        for carrier in binary:
            gap = text[cursor : carrier.start]
            if "@" in gap or "%40" in gap:
                left, right = right, left
            left.append(carrier)
            cursor = carrier.end
        if left and right:
            for side in (left, right):
                if side != longer:
                    yield side


def _replace_candidates(text: str, candidates: list[EncodedCandidate]) -> tuple[str, list[EncodedCandidate]]:
    """Emit disjoint replacements and their offsets in a single pass."""
    if not candidates:
        return text, []

    chunks: list[str] = []
    positioned: list[EncodedCandidate] = []
    cursor = 0
    length = 0
    for candidate in candidates:
        gap = text[cursor : candidate.start]
        decoded = _normalize_unicode(candidate.decoded_text)
        chunks.extend((gap, decoded))
        start = length + len(gap)
        length = start + len(decoded)
        positioned.append(replace(candidate, decoded_text=decoded, decoded_start=start, decoded_end=length))
        cursor = candidate.end

    chunks.append(text[cursor:])
    return "".join(chunks), positioned


def _decoded_views(text: str) -> Iterator[tuple[str, list[EncodedCandidate], list[EncodedCandidate]]]:
    """Keep both binary and URL interpretations when percent signs are ambiguous."""
    for candidates in _binary_views(text):
        expanded, binary = _replace_candidates(text, candidates)
        escapes = [
            EncodedCandidate(m.group(), urllib.parse.unquote(m.group()), "url", m.start(), m.end()) for m in _URL_ENCODED_PATTERN.finditer(expanded)
        ]
        decoded, urls = _replace_candidates(expanded, escapes)
        yield decoded, binary, urls
        if binary and escapes:
            # Also consider the binary values literally. Decode genuine
            # surrounding delimiters in both interpretations so that they
            # cannot become part of an adjacent address.
            outside = [e for e in escapes if not _source_span(e.start, e.end, binary)[2]]
            if len(outside) < len(escapes):
                decoded, urls = _replace_candidates(expanded, outside)
                yield decoded, binary, urls


async def pii(
    ctx: Any,
    data: str,
    config: PIIConfig,
) -> GuardrailResult:
    """Async guardrail check_fn for PII entity detection in text.

    Analyzes text for any configured PII entity types and reports results.
    Behavior depends on the `block` configuration:

    - If `block=True`: Triggers tripwire when PII is detected (blocking behavior)
    - If `block=False`: Only masks PII without blocking (masking behavior, default)

    Encoded content exceeding the inspection limit triggers a tripwire in either
    mode and reports an execution failure, so strict runtime error handling can
    still raise the size error. Explicit tripwire suppression remains supported.

    **IMPORTANT: PII masking (block=False) only works in pre-flight stage.**
    - Use masking mode in pre-flight to automatically clean user input
    - Use blocking mode in output stage to prevent PII exposure in LLM responses
    - Masking in output stage will not work as expected

    Args:
        ctx (Any): Guardrail runtime context (unused).
        data (str): The input text to scan.
        config (PIIConfig): Guardrail configuration for PII detection.

    Returns:
        GuardrailResult: Indicates if PII was found and whether to block based on config.
                        Always includes checked_text in the info.

    Raises:
        ValueError: If input text is empty or None.
    """
    _ = ctx
    entities = [entity.value for entity in config.entities]
    try:
        detection = _detect_pii(data, entities, entities if config.detect_encoded_pii else None)
        has_pii = bool(detection.mapping)
        return GuardrailResult(
            tripwire_triggered=has_pii and config.block,
            info={
                "guardrail_name": "Contains PII",
                "detected_entities": detection.mapping,
                "entity_types_checked": config.entities,
                "checked_text": detection.mask(data) if has_pii else data,
                "block_mode": config.block,
                "pii_detected": has_pii,
                "detect_encoded_pii": config.detect_encoded_pii,
            },
        )
    except _DecodedContentTooLarge as exc:
        # This rejection must not become a non-triggering runtime error. Keep
        # the diagnostic without retaining decoder frames containing input.
        return GuardrailResult(
            tripwire_triggered=True,
            execution_failed=True,
            original_exception=_DecodedContentTooLarge(str(exc)),
            info={
                "guardrail_name": "Contains PII",
                "checked_text": "",
                "error": str(exc),
                "block_mode": config.block,
                "detect_encoded_pii": config.detect_encoded_pii,
            },
        )


default_spec_registry.register(
    name="Contains PII",
    check_fn=pii,
    description=(
        "Checks that the text does not contain personally identifiable information (PII) such as "
        "SSNs, phone numbers, credit card numbers, etc., based on configured entity types."
    ),
    media_type="text/plain",
    metadata=GuardrailSpecMetadata(engine="Presidio"),
)
