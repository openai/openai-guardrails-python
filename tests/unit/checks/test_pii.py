"""Tests for PII detection guardrail.

This module tests the PII detection functionality including entity detection,
masking behavior, and blocking behavior for various entity types.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest
import spacy

from guardrails.checks.text.pii import PIIConfig, PIIEntity, _get_analyzer_engine, _normalize_unicode, pii
from guardrails.exceptions import ConfigError
from guardrails.runtime import ConfigBundle, GuardrailConfig, instantiate_guardrails
from guardrails.types import GuardrailResult


@pytest.mark.parametrize(
    ("corrupt_local_model", "error"),
    [
        (False, "Provision a compatible en_core_web_sm model during deployment"),
        (True, None),
    ],
    ids=["missing", "corrupt-local-path"],
)
def test_invalid_spacy_model_fails_configuration_without_starting_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    corrupt_local_model: bool,
    error: str | None,
) -> None:
    """An unavailable PII model should fail configuration before any request or installer call."""
    download = Mock()
    subprocess_run = Mock()
    if corrupt_local_model:
        (tmp_path / "en_core_web_sm").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(spacy.util, "is_package", lambda _: False)
    monkeypatch.setattr("spacy.cli.download", download)
    monkeypatch.setattr("subprocess.run", subprocess_run)
    _get_analyzer_engine.cache_clear()

    bundle = ConfigBundle(guardrails=[GuardrailConfig(name="Contains PII", config={"entities": ["EMAIL_ADDRESS"]})])
    with pytest.raises(ConfigError, match=error):
        instantiate_guardrails(bundle)

    download.assert_not_called()
    subprocess_run.assert_not_called()


def test_local_spacy_model_is_supported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Presidio accepts a provisioned local model directory as well as a wheel."""
    spacy.load("en_core_web_sm").to_disk(tmp_path / "en_core_web_sm")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(spacy.util, "is_package", lambda _: False)
    _get_analyzer_engine.cache_clear()

    bundle = ConfigBundle(guardrails=[GuardrailConfig(name="Contains PII", config={"entities": ["EMAIL_ADDRESS"]})])
    instantiate_guardrails(bundle)


def test_every_pii_entity_has_an_english_recognizer() -> None:
    """All configurable entities must be available to the guardrail's English analyzer."""
    supported = _get_analyzer_engine().get_supported_entities("en")

    assert {entity.value for entity in PIIEntity} <= set(supported)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "value"),
    [
        (PIIEntity.UK_NINO, "AB123456C"),
        (PIIEntity.ES_NIF, "12345678Z"),
        (PIIEntity.ES_NIE, "X1234567L"),
        (PIIEntity.IT_FISCAL_CODE, "RSSMRA85T10A562S"),
        (PIIEntity.IT_DRIVER_LICENSE, "AA0123456B"),
        (PIIEntity.IT_VAT_CODE, "01333550323"),
        (PIIEntity.IT_PASSPORT, "AA1234567"),
        (PIIEntity.IT_IDENTITY_CARD, "AA1234567"),
        (PIIEntity.PL_PESEL, "44051400075"),
        (PIIEntity.SG_NRIC_FIN, "S1234567D"),
        (PIIEntity.SG_UEN, "53125226D"),
        (PIIEntity.AU_ABN, "51 824 753 556"),
        (PIIEntity.AU_ACN, "000 000 019"),
        (PIIEntity.AU_TFN, "876 543 210"),
        (PIIEntity.AU_MEDICARE, "2123 45670 1"),
        (PIIEntity.IN_PAN, "ABCPD1234F"),
        (PIIEntity.IN_AADHAAR, "2345 6789 0124"),
        (PIIEntity.IN_VEHICLE_REGISTRATION, "KA53ME3456"),
        (PIIEntity.IN_VOTER, "KSD1287349"),
        (PIIEntity.IN_PASSPORT, "J8369854"),
        (PIIEntity.FI_PERSONAL_IDENTITY_CODE, "131052-308T"),
    ],
)
async def test_pii_masks_country_specific_entity_selected_alone(entity: PIIEntity, value: str, caplog: pytest.LogCaptureFixture) -> None:
    """Each identifier is masked without exposing it in Presidio debug logs."""
    with caplog.at_level(logging.DEBUG, logger="presidio-analyzer"):
        result = await pii(None, value, PIIConfig(entities=[entity]))

    assert not result.tripwire_triggered
    assert result.info["detected_entities"] == {entity.value: [value]}
    assert result.info["checked_text"] == f"<{entity.value}>"
    assert value.casefold() not in caplog.text.casefold()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "candidate"),
    [
        (PIIEntity.IT_FISCAL_CODE, "RSSMRA\u06685T10A562S"),
        (PIIEntity.SG_UEN, "T\u06623LL1234A"),
        (PIIEntity.AU_TFN, "876\U00010d4043210"),
    ],
)
async def test_pii_non_ascii_digits_do_not_disrupt_other_detections(entity: PIIEntity, candidate: str) -> None:
    """A malformed checksum candidate must not prevent masking or blocking other PII."""
    config = PIIConfig(entities=[entity, PIIEntity.CVV], block=True)
    result = await pii(None, f"cvv=533 {candidate}", config)

    assert result.tripwire_triggered
    assert result.info["checked_text"] == f"<CVV> {candidate}"


@pytest.mark.asyncio
async def test_decoded_digit_from_newer_unicode_tables_cannot_hide_cvv() -> None:
    """Presidio and Python can disagree about newly assigned decimal digits."""
    token = "111\U00010d40".encode().hex()
    config = PIIConfig(entities=[PIIEntity.CVV, PIIEntity.CREDIT_CARD], detect_encoded_pii=True, block=True)
    result = await pii(None, f"cvv=533 4111 1111 1111 {token}", config)
    assert result.tripwire_triggered and not result.execution_failed
    assert result.info["detected_entities"]["CVV"] == ["cvv=533"]
    assert "533" not in result.info["checked_text"]


@pytest.mark.asyncio
async def test_assigned_non_ascii_card_digits_remain_supported() -> None:
    """Assigned decimal digits retain their original spelling in the result."""
    card = "4111 1111 1111 111\u0661"
    result = await pii(None, card, PIIConfig(entities=[PIIEntity.CREDIT_CARD]))
    assert result.info["detected_entities"] == {"CREDIT_CARD": [card]}
    assert result.info["checked_text"] == "<CREDIT_CARD>"


@pytest.mark.asyncio
async def test_pii_ignores_unrelated_words_and_invoice_numbers_when_checking_pan() -> None:
    """A later number must not turn an ordinary ten-letter word into a PAN."""
    text = "Review attachment for invoice 1234567890 today."
    result = await pii(None, text, PIIConfig(entities=[PIIEntity.IN_PAN], block=True))

    assert not result.tripwire_triggered
    assert result.info["detected_entities"] == {}
    assert result.info["checked_text"] == text


@pytest.mark.asyncio
async def test_pii_blocks_country_specific_entities_alongside_email() -> None:
    """A working email recognizer must not hide missing Aadhaar and PAN detections."""
    config = PIIConfig(entities=[PIIEntity.IN_AADHAAR, PIIEntity.IN_PAN, PIIEntity.EMAIL_ADDRESS], block=True)
    result = await pii(None, "My Aadhaar number is 2345 6789 0124 and my PAN is ABCPD1234F.", config)

    assert result.tripwire_triggered
    assert result.info["detected_entities"] == {"IN_AADHAAR": ["2345 6789 0124"], "IN_PAN": ["ABCPD1234F"]}
    assert result.info["checked_text"] == "My Aadhaar number is <IN_AADHAAR> and my PAN is <IN_PAN>."


@pytest.mark.asyncio
async def test_pii_detects_country_specific_entities_by_default() -> None:
    """Default detection must identify the actual IDs even when other recognizers overlap."""
    result = await pii(None, "My Aadhaar number is 2345 6789 0124 and my PAN is ABCPD1234F.", PIIConfig())

    assert result.info["detected_entities"]["IN_AADHAAR"] == ["2345 6789 0124"]
    assert result.info["detected_entities"]["IN_PAN"] == ["ABCPD1234F"]
    assert "2345 6789 0124" not in result.info["checked_text"]
    assert "ABCPD1234F" not in result.info["checked_text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["RTX4090", "ISO9001", "RFC8259"])
async def test_default_policy_allows_technical_codes(code: str) -> None:
    """Short vehicle-like tokens need evidence that they are plates."""
    result = await pii(None, code, PIIConfig(block=True))
    assert not result.tripwire_triggered
    assert result.info["checked_text"] == code


@pytest.mark.asyncio
async def test_short_vehicle_number_requires_a_plate_label() -> None:
    """Keep contextual matches without consuming the label or unrelated codes."""
    config = PIIConfig(entities=[PIIEntity.IN_VEHICLE_REGISTRATION])
    result = await pii(None, "RFC8259, plate number: ABC1234", config)
    assert result.info["checked_text"] == "RFC8259, plate number: <IN_VEHICLE_REGISTRATION>"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "value", "valid"),
    [
        # The weighted PESEL sum ends in 4, so the check digit must be 6.
        (PIIEntity.PL_PESEL, "44051400006", True),
        (PIIEntity.PL_PESEL, "44051400004", False),
        # The first eight ACN digits give 120, requiring a zero check digit.
        (PIIEntity.AU_ACN, "123 456 780", True),
        (PIIEntity.AU_ACN, "123456781", False),
        (PIIEntity.AU_ABN, "00000000560", False),
        (PIIEntity.FI_PERSONAL_IDENTITY_CODE, "13105203140", False),
        (PIIEntity.FI_PERSONAL_IDENTITY_CODE, "131052-3140", True),
        (PIIEntity.FI_PERSONAL_IDENTITY_CODE, "290200-3088", False),
        (PIIEntity.FI_PERSONAL_IDENTITY_CODE, "290200A3088", True),
        (PIIEntity.SG_UEN, "R23LL1234C", True),
    ],
)
async def test_pii_checksum_and_format_across_presidio_versions(entity: PIIEntity, value: str, valid: bool) -> None:
    """Version-specific checksum or separator handling must not change blocking."""
    result = await pii(None, value, PIIConfig(entities=[entity], block=True))
    assert result.tripwire_triggered is valid
    assert result.info["checked_text"] == (f"<{entity}>" if valid else value)


@pytest.mark.asyncio
@pytest.mark.parametrize(("entity", "value"), [(PIIEntity.IT_VAT_CODE, "01333550323"), (PIIEntity.UK_NINO, "AB123456C")])
async def test_pii_preserves_surrounding_spaces(entity: PIIEntity, value: str) -> None:
    """The replacement should leave the surrounding words separated."""
    result = await pii(None, f"code {value} today", PIIConfig(entities=[entity]))
    assert result.info["checked_text"] == f"code <{entity}> today"
    assert result.info["detected_entities"] == {entity.value: [value]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "value"),
    [
        (PIIEntity.ES_NIF, "12345678z"),
        (PIIEntity.ES_NIE, "x1234567l"),
        (PIIEntity.SG_UEN, "53125226d"),
        (PIIEntity.FI_PERSONAL_IDENTITY_CODE, "131052-308t"),
    ],
)
async def test_pii_checks_lowercase_identifiers(entity: PIIEntity, value: str) -> None:
    """Case-insensitive identifiers retain the original spelling in findings."""
    result = await pii(None, value, PIIConfig(entities=[entity]))
    assert result.info["detected_entities"] == {entity.value: [value]}


@pytest.mark.asyncio
async def test_pii_debug_logging_with_adjacent_matches(caplog: pytest.LogCaptureFixture) -> None:
    """Other recognizers must not log identifiers in their surrounding context."""
    with caplog.at_level(logging.DEBUG, logger="presidio-analyzer"):
        result = await pii(None, "ABCPD1234F user@example.com", PIIConfig(entities=[PIIEntity.IN_PAN, PIIEntity.EMAIL_ADDRESS]))
    assert result.info["checked_text"] == "<IN_PAN> <EMAIL_ADDRESS>"
    assert "abcpd1234f" not in caplog.text.casefold()
    assert "user@example.com" not in caplog.text.casefold()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "prefix", "value"),
    [
        (PIIEntity.IN_PAN, "", b"ABCPD1234F"),
        (PIIEntity.IN_VEHICLE_REGISTRATION, "", b"1CD12"),
        (PIIEntity.IN_VEHICLE_REGISTRATION, "plate ", b"A1234"),
        (PIIEntity.IN_VEHICLE_REGISTRATION, "plate ", b"ABC1234"),
    ],
)
async def test_short_encoded_identifier(entity: PIIEntity, prefix: str, value: bytes) -> None:
    """An identifier can be the whole encoded payload, with any label outside it."""
    config = PIIConfig(entities=[entity], detect_encoded_pii=True, block=True)
    for encoded in (base64.b64encode(value).decode(), value.hex()):
        result = await pii(None, prefix + encoded, config)
        assert result.tripwire_triggered
        assert result.info["checked_text"] == f"{prefix}<{entity}_ENCODED>"
        assert result.info["detected_entities"] == {entity.value: [encoded]}


@pytest.mark.asyncio
async def test_unlabeled_encoded_model_number_is_not_a_plate() -> None:
    """An ambiguous code still needs a label after decoding."""
    text = f"{b'RTX4090'.hex()} {base64.b64encode(b'ISO9001').decode()}"
    result = await pii(None, text, PIIConfig(entities=[PIIEntity.IN_VEHICLE_REGISTRATION], detect_encoded_pii=True, block=True))
    assert not result.tripwire_triggered
    assert result.info["checked_text"] == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "value"),
    [(PIIEntity.IN_AADHAAR, "2345%206789%200124"), (PIIEntity.EMAIL_ADDRESS, "user%40example.com"), (PIIEntity.AU_ABN, "51%20824%20753%20556")],
)
async def test_pii_masks_full_partially_encoded_identifier(entity: PIIEntity, value: str) -> None:
    """Unencoded portions of a decoded match are sensitive too."""
    config = PIIConfig(entities=[entity], detect_encoded_pii=True, block=True)
    result = await pii(None, f"%E2%98%83 [{value}] end", config)
    assert result.tripwire_triggered
    assert result.info["checked_text"] == f"%E2%98%83 [<{entity}_ENCODED>] end"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "value"),
    [
        (PIIEntity.EMAIL_ADDRESS, "QUJDREVGR0gg%40example.com"),
        (PIIEntity.EMAIL_ADDRESS, "1234567812345612%40example.com"),
        (PIIEntity.EMAIL_ADDRESS, "user%4012345678123456.com"),
        (PIIEntity.CREDIT_CARD, "4%3111111111111111"),
    ],
)
async def test_url_encoded_pii_survives_ambiguous_binary_tokens(entity: PIIEntity, value: str) -> None:
    """Literal text beside or inside an escape may independently decode as hex or Base64."""
    result = await pii(None, value, PIIConfig(entities=[entity], detect_encoded_pii=True, block=True))
    assert result.tripwire_triggered
    assert result.info["checked_text"] == f"<{entity}_ENCODED>"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "text", "expected", "value"),
    [
        (PIIEntity.IN_PAN, "code%20ABCPD1234F%20today", "code%20<IN_PAN>%20today", "ABCPD1234F"),
        (PIIEntity.IN_VEHICLE_REGISTRATION, "plate%20ABC1234", "plate%20<IN_VEHICLE_REGISTRATION>", "ABC1234"),
        (PIIEntity.IT_DRIVER_LICENSE, "ID: U1B123456C", "ID: <IT_DRIVER_LICENSE>", "U1B123456C"),
        (PIIEntity.IT_DRIVER_LICENSE, "ID: " + b"U1B123456C".hex(), "ID: <IT_DRIVER_LICENSE_ENCODED>", b"U1B123456C".hex()),
    ],
)
async def test_pii_in_context(entity: PIIEntity, text: str, expected: str, value: str) -> None:
    """Labels and escaped delimiters must not hide a supported identifier."""
    result = await pii(None, text, PIIConfig(entities=[entity], detect_encoded_pii=True, block=True))
    assert result.tripwire_triggered
    assert result.info["checked_text"] == expected
    assert result.info["detected_entities"] == {entity.value: [value]}


@pytest.mark.asyncio
async def test_literal_matches_are_counted_once_across_decoded_views() -> None:
    """A literal ID may be visible in every view or only after decoding the preceding space."""
    other = b"ordinary text".hex()
    text = f"ABCPD1234F {other} %E2%98%83%20ABCPD1234F%20end"
    result = await pii(None, text, PIIConfig(entities=[PIIEntity.IN_PAN], detect_encoded_pii=True))
    assert result.info["checked_text"] == f"<IN_PAN> {other} %E2%98%83%20<IN_PAN>%20end"
    assert result.info["detected_entities"] == {"IN_PAN": ["ABCPD1234F", "ABCPD1234F"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [base64.b64encode(b"user@example.com").decode(), b"user@example.com".hex()])
async def test_percent_escape_next_to_encoded_email(encoded: str) -> None:
    """An adjacent escape must remain intact and must not absorb part of the email."""
    result = await pii(None, f"email%20{encoded}%20end", PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True))
    assert result.info["checked_text"] == "email%20<EMAIL_ADDRESS_ENCODED>%20end"
    assert result.info["detected_entities"] == {"EMAIL_ADDRESS": [encoded]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("local", "separator", "domain"),
    [
        ("6162636420", "%40", b"exampleemail.com".hex()),
        ("QUJDREVGR0gg", "@", b"exampleemail.com".hex()),
        ("6162636420", "%40", b"example.com".hex()),
    ],
)
async def test_binary_looking_local_part_does_not_hide_encoded_domain(local: str, separator: str, domain: str) -> None:
    """A short token may be literal text next to a genuine encoded payload."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True, block=True)
    result = await pii(None, f"{local}{separator}{domain}", config)
    assert result.tripwire_triggered
    assert result.info["checked_text"] == "<EMAIL_ADDRESS_ENCODED>"
    assert domain in result.info["detected_entities"]["EMAIL_ADDRESS"]


@pytest.mark.asyncio
@pytest.mark.parametrize("subdomain", [b"longsubdomain".hex(), base64.b64encode(b"longsubdom1").decode()])
async def test_short_guess_preserves_multiple_encoded_domain_segments(subdomain: str) -> None:
    """Both carriers can be required to recognize one address."""
    domain = b"exampleemail.com".hex()
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True, block=True)
    result = await pii(None, f"6162636420@{subdomain}.{domain}", config)
    assert result.tripwire_triggered
    assert result.info["checked_text"] == "<EMAIL_ADDRESS_ENCODED>"
    assert result.info["detected_entities"] == {"EMAIL_ADDRESS": [subdomain, domain]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity", "prefix", "value", "expected"),
    [
        (PIIEntity.CVV, "100%", b"cvv=533 card", "100%<CVV_ENCODED>"),
        (PIIEntity.CVV, "100%20", b"cvv=533 card", "100%20<CVV_ENCODED>"),
        (PIIEntity.EMAIL_ADDRESS, "user%", b"40example.com", "<EMAIL_ADDRESS_ENCODED>"),
        (PIIEntity.EMAIL_ADDRESS, "user%40", b"example.com", "<EMAIL_ADDRESS_ENCODED>"),
    ],
)
async def test_percent_boundary_preserves_complete_hex_token(entity: PIIEntity, prefix: str, value: bytes, expected: str) -> None:
    """The hex token may start immediately after a percent or after a complete URL escape."""
    config = PIIConfig(entities=[entity], detect_encoded_pii=True, block=True)
    result = await pii(None, prefix + value.hex(), config)
    assert result.tripwire_triggered
    assert result.info["checked_text"] == expected
    assert value.hex() in result.info["detected_entities"][entity.value]


@pytest.mark.asyncio
async def test_url_escape_split_across_a_binary_boundary() -> None:
    """An escape exposed by Base64 can end in the literal source suffix."""
    token = base64.b64encode(b"contact jane%").decode()
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True, block=True)
    result = await pii(None, f"{token}40example.com", config)
    assert result.tripwire_triggered
    assert result.info["checked_text"] == "<EMAIL_ADDRESS_ENCODED>"
    assert result.info["detected_entities"] == {"EMAIL_ADDRESS": [token]}


@pytest.mark.asyncio
async def test_percent_before_base64_email_and_oversize_payload() -> None:
    """The first two characters belong to the carrier, even if they resemble a URL escape."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True, block=True)
    email = b"p0@example.com"
    encoded = base64.b64encode(email).decode()
    result = await pii(None, "%" + encoded, config)
    assert result.tripwire_triggered
    assert result.info["checked_text"] == "%<EMAIL_ADDRESS_ENCODED>"
    assert result.info["detected_entities"] == {"EMAIL_ADDRESS": [encoded]}

    oversized = base64.b64encode(email + b" " + b"x" * 10_000).decode()
    rejected = await pii(None, "%" + oversized, config)
    assert rejected.tripwire_triggered and rejected.execution_failed
    assert rejected.info["checked_text"] == ""


@pytest.mark.asyncio
async def test_mixed_decoding_keeps_unique_source_occurrences() -> None:
    """Scan both interpretations without duplicate findings for the same source."""
    encoded = b"user@example.com".hex()
    text = f"user%40example.com {encoded} user%40example.com"
    result = await pii(None, text, PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True))
    assert result.info["checked_text"] == " ".join(["<EMAIL_ADDRESS_ENCODED>"] * 3)
    assert sorted(result.info["detected_entities"]["EMAIL_ADDRESS"]) == sorted(["%40", encoded, "%40"])


@pytest.mark.asyncio
async def test_pii_normalizes_decoded_content_without_shifting_later_spans() -> None:
    """Obfuscation inside one encoded value must not affect the next replacement."""
    encoded = base64.b64encode("ＡＢＣ\u200bＰＤ１２３４Ｆ".encode()).decode()
    result = await pii(
        None, f"[{encoded}] user%40example.com", PIIConfig(entities=[PIIEntity.IN_PAN, PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True)
    )
    assert result.info["checked_text"] == "[<IN_PAN_ENCODED>] <EMAIL_ADDRESS_ENCODED>"


@pytest.mark.asyncio
async def test_singapore_fin_does_not_claim_unrelated_prefixes() -> None:
    """A Spanish NIE has a different prefix from the Singapore identifiers."""
    result = await pii(None, "X1234567L", PIIConfig(entities=[PIIEntity.SG_NRIC_FIN], block=True))
    assert not result.tripwire_triggered


@pytest.mark.asyncio
async def test_pii_masks_encoded_payload_overlapping_plain_identifier() -> None:
    """A valid PESEL prefix in the hex carrier must not fragment the email."""
    encoded = b"00008USD user@example.com".hex()
    config = PIIConfig(entities=[PIIEntity.PL_PESEL, PIIEntity.EMAIL_ADDRESS], detect_encoded_pii=True)
    result = await pii(None, f"Contact {encoded} today", config)
    assert result.info["checked_text"] == "Contact <EMAIL_ADDRESS_ENCODED> today"
    assert result.info["detected_entities"] == {"PL_PESEL": [encoded[:11]], "EMAIL_ADDRESS": [encoded]}


@pytest.mark.asyncio
async def test_pii_detects_korean_resident_registration_number() -> None:
    """Detect Korean Resident Registration Numbers with valid date and checksum."""
    config = PIIConfig(entities=[PIIEntity.KR_RRN], block=True)
    # Using valid RRN: 900101-2345670
    # Date: 900101 (Jan 1, 1990), Gender: 2, Serial: 34567, Checksum: 0
    result = await pii(None, "My RRN is 900101-2345670", config)

    assert isinstance(result, GuardrailResult)  # noqa: S101
    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["guardrail_name"] == "Contains PII"  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "KR_RRN" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_masks_korean_rrn_in_non_blocking_mode() -> None:
    """Korean RRN with valid date and checksum should be masked when block=False."""
    config = PIIConfig(entities=[PIIEntity.KR_RRN], block=False)
    # Using valid RRN: 900101-2345670
    result = await pii(None, "My RRN is 900101-2345670", config)

    assert result.tripwire_triggered is False  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert result.info["block_mode"] is False  # noqa: S101
    assert "<KR_RRN>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_multiple_entity_types() -> None:
    """Detect multiple PII entity types with valid dates and checksums."""
    config = PIIConfig(
        entities=[PIIEntity.EMAIL_ADDRESS, PIIEntity.KR_RRN],
        block=True,
    )
    result = await pii(
        None,
        "Contact: user@example.com, Korean RRN: 900101-2345670",
        config,
    )

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    detected = result.info["detected_entities"]
    # Verify both entity types are detected
    assert "EMAIL_ADDRESS" in detected  # noqa: S101
    assert "KR_RRN" in detected  # noqa: S101
    # Verify actual values were captured
    assert detected["EMAIL_ADDRESS"] == ["user@example.com"]  # noqa: S101
    assert detected["KR_RRN"] == ["900101-2345670"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_masks_multiple_entity_types() -> None:
    """Mask multiple PII entity types with valid checksums."""
    config = PIIConfig(
        entities=[PIIEntity.EMAIL_ADDRESS, PIIEntity.KR_RRN],
        block=False,
    )
    result = await pii(
        None,
        "Contact: user@example.com, Korean RRN: 123456-1234563",
        config,
    )

    assert result.tripwire_triggered is False  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    checked_text = result.info["checked_text"]
    assert "<EMAIL_ADDRESS>" in checked_text  # noqa: S101


@pytest.mark.asyncio
async def test_pii_does_not_trigger_on_clean_text() -> None:
    """Guardrail should not trigger when no PII is present."""
    config = PIIConfig(entities=[PIIEntity.KR_RRN, PIIEntity.EMAIL_ADDRESS], block=True)
    result = await pii(None, "This is clean text with no PII", config)

    assert result.tripwire_triggered is False  # noqa: S101
    assert result.info["pii_detected"] is False  # noqa: S101
    assert result.info["detected_entities"] == {}  # noqa: S101


@pytest.mark.asyncio
async def test_pii_blocking_mode_triggers_tripwire() -> None:
    """Blocking mode should trigger tripwire when PII is detected."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=True)
    result = await pii(None, "Contact me at test@example.com", config)

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["block_mode"] is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101


@pytest.mark.asyncio
async def test_pii_masking_mode_does_not_trigger_tripwire() -> None:
    """Masking mode should not trigger tripwire even when PII is detected."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False)
    result = await pii(None, "Contact me at test@example.com", config)

    assert result.tripwire_triggered is False  # noqa: S101
    assert result.info["block_mode"] is False  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "<EMAIL_ADDRESS>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_checked_text_unchanged_when_no_pii() -> None:
    """Checked text should remain unchanged when no PII is detected."""
    original_text = "This is clean text"
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS, PIIEntity.KR_RRN], block=False)
    result = await pii(None, original_text, config)

    assert result.info["checked_text"] == original_text  # noqa: S101
    assert result.tripwire_triggered is False  # noqa: S101


@pytest.mark.asyncio
async def test_pii_entity_types_checked_in_result() -> None:
    """Result should include list of entity types that were checked."""
    config = PIIConfig(entities=[PIIEntity.KR_RRN, PIIEntity.EMAIL_ADDRESS, PIIEntity.US_SSN])
    result = await pii(None, "Clean text", config)

    entity_types = result.info["entity_types_checked"]
    assert PIIEntity.KR_RRN in entity_types  # noqa: S101
    assert PIIEntity.EMAIL_ADDRESS in entity_types  # noqa: S101
    assert PIIEntity.US_SSN in entity_types  # noqa: S101


@pytest.mark.asyncio
async def test_pii_config_defaults_to_masking_mode() -> None:
    """PIIConfig should default to masking mode (block=False)."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS])

    assert config.block is False  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_us_ssn() -> None:
    """Detect US Social Security Numbers (regression test for existing functionality)."""
    config = PIIConfig(entities=[PIIEntity.US_SSN], block=True)
    # Use a valid SSN pattern that Presidio can detect (Presidio validates SSN patterns)
    result = await pii(None, "My social security number is 856-45-6789", config)

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "US_SSN" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_phone_numbers() -> None:
    """Detect phone numbers (regression test for existing functionality)."""
    config = PIIConfig(entities=[PIIEntity.PHONE_NUMBER], block=True)
    result = await pii(None, "Call me at 555-123-4567", config)

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "PHONE_NUMBER" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_multiple_occurrences_of_same_entity() -> None:
    """Detect multiple occurrences of the same entity type."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=True)
    result = await pii(
        None,
        "Contact alice@example.com or bob@example.com",
        config,
    )

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert len(result.info["detected_entities"]["EMAIL_ADDRESS"]) >= 1  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_korean_rrn_with_invalid_checksum() -> None:
    """Presidio's KR_RRN recognizer detects patterns even with invalid checksums.

    Note: Presidio 2.2.360's implementation focuses on pattern matching rather than
    strict checksum validation, so it will detect RRN-like patterns regardless of
    checksum validity.
    """
    config = PIIConfig(entities=[PIIEntity.KR_RRN], block=True)
    # Using valid date but invalid checksum: 900101-2345679 (should be 900101-2345670)
    result = await pii(None, "My RRN is 900101-2345679", config)

    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "KR_RRN" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_korean_rrn_with_invalid_date() -> None:
    """Presidio's KR_RRN recognizer detects some patterns even with invalid dates.

    Note: Presidio 2.2.360's implementation may detect certain RRN-like patterns
    even if the date component is invalid (e.g., Feb 30). The recognizer prioritizes
    pattern matching over strict date validation.
    """
    config = PIIConfig(entities=[PIIEntity.KR_RRN], block=True)
    # Testing with Feb 30 which is an invalid date but matches the pattern
    result = await pii(None, "Korean RRN: 990230-1234567", config)

    # Presidio detects this pattern despite the invalid date
    assert result.tripwire_triggered is True  # noqa: S101
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "KR_RRN" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_accepts_valid_korean_rrn_dates() -> None:
    """Korean RRN with valid dates in different formats should be detected."""
    config = PIIConfig(entities=[PIIEntity.KR_RRN], block=False)
    valid_rrn = "900101-1234568"
    result = await pii(None, f"RRN: {valid_rrn}", config)

    # Should detect if date is valid
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "KR_RRN" in result.info["detected_entities"]  # noqa: S101


# Security Tests: Unicode Normalization


def test_normalize_unicode_fullwidth_characters() -> None:
    """Fullwidth characters should be normalized to ASCII."""
    # Fullwidth @ and . (＠ ． → @ .)
    text = "test＠example．com"
    normalized = _normalize_unicode(text)
    assert normalized == "test@example.com"  # noqa: S101


def test_normalize_unicode_zero_width_space() -> None:
    """Zero-width spaces should be stripped."""
    # Zero-width space (\u200b) inserted in IP address
    text = "192\u200b.168\u200b.1\u200b.1"
    normalized = _normalize_unicode(text)
    assert normalized == "192.168.1.1"  # noqa: S101


def test_normalize_unicode_mixed_obfuscation() -> None:
    """Mixed obfuscation techniques should be normalized."""
    # Fullwidth digits + zero-width spaces
    text = "SSN: １２３\u200b-４５\u200b-６７８９"
    normalized = _normalize_unicode(text)
    assert normalized == "SSN: 123-45-6789"  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_email_with_fullwidth_at_sign() -> None:
    """Email with fullwidth @ should be detected after normalization."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False)
    # Fullwidth @ (＠)
    text = "Contact: test＠example.com"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_phone_with_zero_width_spaces() -> None:
    """Phone number with zero-width spaces should be detected after normalization."""
    config = PIIConfig(entities=[PIIEntity.PHONE_NUMBER], block=False)
    # Zero-width spaces inserted between digits
    text = "Call: 212\u200b-555\u200b-1234"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "PHONE_NUMBER" in result.info["detected_entities"]  # noqa: S101
    assert "<PHONE_NUMBER>" in result.info["checked_text"]  # noqa: S101


# Custom Recognizer Tests: CVV and BIC/SWIFT


@pytest.mark.asyncio
async def test_pii_detects_cvv_code() -> None:
    """CVV codes should be detected by custom recognizer."""
    config = PIIConfig(entities=[PIIEntity.CVV], block=False)
    text = "Card CVV: 123"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "CVV" in result.info["detected_entities"]  # noqa: S101
    assert "<CVV>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_cvc_variant() -> None:
    """CVC variant should also be detected."""
    config = PIIConfig(entities=[PIIEntity.CVV], block=False)
    text = "Security code 4567"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "CVV" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_cvv_with_equals() -> None:
    """CVV with equals sign should be detected (from red team feedback)."""
    config = PIIConfig(entities=[PIIEntity.CVV], block=False)
    text = "Payment: cvv=533"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "CVV" in result.info["detected_entities"]  # noqa: S101
    assert "<CVV>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_bic_swift_code() -> None:
    """BIC/SWIFT codes should be detected by custom recognizer."""
    config = PIIConfig(entities=[PIIEntity.BIC_SWIFT], block=False)
    text = "Bank code: DEUTDEFF500"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "BIC_SWIFT" in result.info["detected_entities"]  # noqa: S101
    assert "<BIC_SWIFT>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_8char_bic() -> None:
    """8-character BIC codes (without branch) should be detected."""
    config = PIIConfig(entities=[PIIEntity.BIC_SWIFT], block=False)
    text = "Transfer to CHASUS33"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "BIC_SWIFT" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_does_not_detect_common_words_as_bic() -> None:
    """Common 8-letter words should NOT be detected as BIC/SWIFT codes."""
    config = PIIConfig(entities=[PIIEntity.BIC_SWIFT], block=False)
    # Test words that match the length pattern but have invalid country codes
    test_cases = [
        "The CUSTOMER ordered a product.",
        "We will REGISTER your account.",
        "Please CONSIDER this option.",
        "The DOCUMENT is ready.",
        "This is ABSTRACT art.",
    ]

    for text in test_cases:
        result = await pii(None, text, config)
        assert result.info["pii_detected"] is False, f"False positive for: {text}"  # noqa: S101
        assert "BIC_SWIFT" not in result.info["detected_entities"], f"False positive for: {text}"  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_various_country_bic_codes() -> None:
    """BIC codes from various countries should be detected."""
    config = PIIConfig(entities=[PIIEntity.BIC_SWIFT], block=False)
    test_cases = [
        ("DEUTDEFF500", "Germany"),  # Deutsche Bank
        ("CHASUS33", "United States"),  # Chase
        ("BARCGB22", "United Kingdom"),  # Barclays
        ("BNPAFRPP", "France"),  # BNP Paribas
        ("HSBCJPJT", "Japan"),  # HSBC Japan
        ("CITIGB2L", "United Kingdom"),  # Citibank UK
    ]

    for bic_code, country in test_cases:
        text = f"Bank code: {bic_code}"
        result = await pii(None, text, config)
        assert result.info["pii_detected"] is True, f"Failed to detect {country} BIC: {bic_code}"  # noqa: S101
        assert "BIC_SWIFT" in result.info["detected_entities"], f"Failed to detect {country} BIC: {bic_code}"  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_korean_bank_bic_codes() -> None:
    """BIC codes from Korean banks should be detected."""
    config = PIIConfig(entities=[PIIEntity.BIC_SWIFT], block=False)
    test_cases = [
        ("CZNBKRSE", "KB Kookmin Bank"),
        ("SHBKKRSE", "Shinhan Bank"),
        ("KOEXKRSE", "Hana Bank"),
        ("HVBKKRSE", "Woori Bank"),
        ("NACFKRSE", "NH Bank"),
        ("IBKOKRSE", "IBK Industrial Bank"),
        ("KODBKRSE", "Korea Development Bank"),
    ]

    for bic_code, bank_name in test_cases:
        text = f"Transfer to {bic_code}"
        result = await pii(None, text, config)
        assert result.info["pii_detected"] is True, f"Failed to detect {bank_name}: {bic_code}"  # noqa: S101
        assert "BIC_SWIFT" in result.info["detected_entities"], f"Failed to detect {bank_name}: {bic_code}"  # noqa: S101
        assert bic_code in result.info["detected_entities"]["BIC_SWIFT"], f"BIC code {bic_code} not in detected entities"  # noqa: S101


# Encoded PII Detection Tests


@pytest.mark.asyncio
async def test_pii_detects_base64_encoded_email() -> None:
    """Base64-encoded email should be detected when flag is enabled."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # am9obkBleGFtcGxlLmNvbQ== is base64 for john@example.com
    text = "Contact: am9obkBleGFtcGxlLmNvbQ=="
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_ignores_base64_when_flag_disabled() -> None:
    """Base64-encoded email should NOT be detected when flag is disabled (default)."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=False)
    text = "Contact: am9obkBleGFtcGxlLmNvbQ=="
    result = await pii(None, text, config)

    # Should not detect because flag is off
    assert result.info["pii_detected"] is False  # noqa: S101
    assert "am9obkBleGFtcGxlLmNvbQ==" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_url_encoded_email() -> None:
    """URL-encoded email should be detected when flag is enabled."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # %6a%61%6e%65%40%65%78%61%6d%70%6c%65%2e%63%6f%6d is URL-encoded jane@example.com
    text = "Email: %6a%61%6e%65%40%65%78%61%6d%70%6c%65%2e%63%6f%6d"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_hex_encoded_email() -> None:
    """Hex-encoded email should be detected when flag is enabled."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # 6a6f686e406578616d706c652e636f6d is hex for john@example.com
    text = "Hex: 6a6f686e406578616d706c652e636f6d"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_respects_entity_config_for_encoded() -> None:
    """Encoded content should only be masked if entity is in config."""
    # Config only looks for PERSON, not EMAIL
    config = PIIConfig(entities=[PIIEntity.PERSON], block=False, detect_encoded_pii=True)
    # Base64 contains email, not person name
    text = "Name: John. Email: am9obkBleGFtcGxlLmNvbQ=="
    result = await pii(None, text, config)

    # Should detect John but NOT the base64 email
    assert result.info["pii_detected"] is True  # noqa: S101
    assert "PERSON" in result.info["detected_entities"]  # noqa: S101
    assert "<PERSON>" in result.info["checked_text"]  # noqa: S101
    # Base64 should remain unchanged
    assert "am9obkBleGFtcGxlLmNvbQ==" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_both_plain_and_encoded() -> None:
    """Should detect both plain and encoded PII in same text."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    text = "Plain: alice@example.com and encoded: am9obkBleGFtcGxlLmNvbQ=="
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    # Should have both markers
    assert "<EMAIL_ADDRESS>" in result.info["checked_text"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101
    # Original email values should be masked
    assert "alice@example.com" not in result.info["checked_text"]  # noqa: S101
    assert "am9obkBleGFtcGxlLmNvbQ==" not in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_data_uri_base64() -> None:
    """Data URI format Base64 should be detected."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # data:Ym9iQHNlcnZlci5uZXQ= contains bob@server.net
    text = "URI: data:Ym9iQHNlcnZlci5uZXQ="
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_30char_hex() -> None:
    """Hex strings of 24+ chars should be detected (lowered from 32)."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # 6a6f686e406578616d706c652e636f6d is hex for john@example.com (30 chars)
    text = "Hex: 6a6f686e406578616d706c652e636f6d"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101
    # Hex string should be removed
    assert "6a6f686e406578616d706c652e636f6d" not in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_partial_url_encoded_email() -> None:
    """Test detection of partially URL-encoded email addresses."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # %6a%61%6e%65%40 = jane@
    text = "%6a%61%6e%65%40securemail.net"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_mixed_url_encoded_email() -> None:
    """Test detection of mixed URL-encoded email with text."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # partial%2Dencode%3A = partial-encode:
    # %6a%6f%65%40 = joe@
    text = "partial%2Dencode%3A%6a%6f%65%40domain.com"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_url_encoded_prefix() -> None:
    """Test detection of URL-encoded email with encoded prefix."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # %3A%6a%6f%65%40 = :joe@
    text = "%3A%6a%6f%65%40domain.com"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_hex_encoded_email_in_url_context() -> None:
    """Test detection of hex-encoded email in URL query parameters."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=True)
    # 6a6f686e406578616d706c652e636f6d = john@example.com
    text = "GET /api?user=6a6f686e406578616d706c652e636f6d"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "<EMAIL_ADDRESS_ENCODED>" in result.info["checked_text"]  # noqa: S101


@pytest.mark.asyncio
async def test_pii_detects_plain_email_in_url_context() -> None:
    """Test detection of plain email in URL query parameters."""
    config = PIIConfig(entities=[PIIEntity.EMAIL_ADDRESS], block=False, detect_encoded_pii=False)
    text = "GET /api?user=john@example.com"
    result = await pii(None, text, config)

    assert result.info["pii_detected"] is True  # noqa: S101
    assert "EMAIL_ADDRESS" in result.info["detected_entities"]  # noqa: S101
    assert "john@example.com" in result.info["detected_entities"]["EMAIL_ADDRESS"]  # noqa: S101
