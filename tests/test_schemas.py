import pytest
from pydantic import ValidationError

from serving.schemas import Transaction
from src.config import FEATURES


def valid_payload():
    return {name: 0.1 for name in FEATURES}


def test_valid_payload_is_accepted():
    tx = Transaction(**valid_payload())
    assert tx.Amount == 0.1
    assert tx.transaction_id is None


def test_missing_feature_is_rejected():
    payload = valid_payload()
    del payload["V7"]
    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_negative_amount_is_rejected():
    payload = valid_payload()
    payload["Amount"] = -1.0
    with pytest.raises(ValidationError):
        Transaction(**payload)


@pytest.mark.parametrize("bad_value", ["abc", None, float("nan"), float("inf")])
def test_bad_values_are_rejected(bad_value):
    payload = valid_payload()
    payload["V1"] = bad_value
    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_extra_field_is_rejected():
    payload = valid_payload()
    payload["unexpected"] = 1
    with pytest.raises(ValidationError):
        Transaction(**payload)
