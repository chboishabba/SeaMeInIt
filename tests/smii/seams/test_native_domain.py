import pytest
from smii.seams.native_domain import native_count, valid_domain, native_domain_authorized, require_native_carrier


@pytest.mark.parametrize("n", [4, 3240, 9384, 10475, 19001])
def test_actual_native_count_and_bytes(n):
    label = f"A_v{n}"
    assert native_count(label) == n and valid_domain(label)
    policy = dict(body_version="smii.body_carrier_receipt.v2", body_label=label,
                  body_count=n, cost_count=n)
    assert native_domain_authorized(label, **policy)
    assert not native_domain_authorized("A_v1", **policy)
    assert not native_domain_authorized(label, **{**policy, "cost_count": n+1})
    carrier = dict(body_label=label, body_count=n, face_count=2*n, mesh_count=n,
                   mesh_faces=2*n, expected_hash="a"*64, actual_hash="a"*64)
    require_native_carrier(label, **carrier)
    with pytest.raises(ValueError, match="bytes"):
        require_native_carrier(label, **{**carrier, "actual_hash": "b"*64})
    with pytest.raises(ValueError, match="incidence"):
        require_native_carrier(label, **{**carrier, "mesh_faces": 2*n-1})
    with pytest.raises(ValueError, match="topology"):
        require_native_carrier("A_v1", **carrier)


@pytest.mark.parametrize("label", ["A_v0", "A_v01", "A_v-2", "A_v1.0", "A_v1\n", "A_v", "B_v10475"])
def test_invalid_labels(label):
    assert native_count(label) is None and not valid_domain(label)


def test_legacy_exception_does_not_extend_to_v2():
    legacy = dict(body_version=None, body_label="legacy", body_count=4, cost_count=4)
    assert native_domain_authorized("A_v3240", **legacy)
    assert not native_domain_authorized("A_v10475", **legacy)
    assert valid_domain("B_v9438")
    assert not native_domain_authorized("A_v3240", **{**legacy, "body_version": "smii.body_carrier_receipt.v2"})
