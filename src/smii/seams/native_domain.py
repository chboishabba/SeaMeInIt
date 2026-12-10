"""Native solve-domain policy: counts are labels, not carrier identity."""
import re

LEGACY_DOMAINS = ("A_v3240", "A_v9384", "B_v9438")


def native_count(domain):
    match = re.fullmatch(r"A_v([1-9][0-9]*)", domain) if isinstance(domain, str) else None
    return int(match.group(1)) if match and len(match.group(1)) <= 12 else None


def valid_domain(domain):
    return domain in LEGACY_DOMAINS or native_count(domain) is not None


def native_domain_authorized(domain, *, body_version, body_label, body_count, cost_count):
    """Keep the historical v1 exception; v2 must match the actual carrier roster."""
    if body_version != "smii.body_carrier_receipt.v2":
        return domain == "A_v3240"
    n = native_count(domain)
    return n is not None and domain == body_label and n == body_count == cost_count


def require_native_carrier(domain, *, body_label, body_count, face_count,
                           mesh_count, mesh_faces, expected_hash, actual_hash):
    """New v2 producer gate. Exact byte identity supplements ordered count checks."""
    n = native_count(domain)
    if n is None or domain != body_label or n != body_count or n != mesh_count:
        raise ValueError("Native solve domain does not match actual body topology")
    if face_count != mesh_faces or expected_hash != actual_hash:
        raise ValueError("Native mesh bytes or incidence do not match authorized body")
