import hashlib

import pytest

from pokemon.scale_publish import prefix_digest, receipt_chain


def test_prefix_is_independent_of_live_appends(tmp_path):
    journal = tmp_path / "races.jsonl"
    journal.write_bytes(b"a\nb\nc")
    assert prefix_digest(journal, 2) == hashlib.sha256(b"a\nb\n").hexdigest()
    with pytest.raises(ValueError, match="incomplete"):
        prefix_digest(journal, 3)
    journal.write_bytes(b"a\nb\nc\n")
    assert prefix_digest(journal, 2) == hashlib.sha256(b"a\nb\n").hexdigest()


def test_receipt_chain_rejects_step_mismatch_and_changes_on_edit(tmp_path):
    folder = tmp_path / "checkpoints" / "000000000001"
    folder.mkdir(parents=True)
    path = folder / "receipt.json"
    path.write_text('{"step":1,"payload":"abc"}')
    before = receipt_chain(tmp_path, 1)
    path.write_text('{"step":1,"payload":"def"}')
    assert receipt_chain(tmp_path, 1) != before
    path.write_text('{"step":2}')
    with pytest.raises(ValueError, match="sequence"):
        receipt_chain(tmp_path, 1)
