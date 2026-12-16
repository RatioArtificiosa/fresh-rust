"""Shared registry of mutation operators and their target diagnostics."""

from __future__ import annotations

# Operator name -> target diagnostic group. The mutator only keeps a mutation
# when rustc rejects the mutated program with the primary diagnostic in the
# target group.
OPERATORS: dict[str, str] = {
    "int_literal_to_bool": "E0308",
    "string_literal_to_int": "E0308",
    "break_path": "E0433",
    "misspell_method": "E0599",
    "inject_trait_bound_failure": "E0277",
    "inject_use_after_move": "E0382",
    "inject_borrow_conflict": "E0502/E0499",
    "inject_two_mutable_borrows": "E0502/E0499",
    "inject_undefined_value": "E0425",
    "inject_local_reference_return": "E0597/E0515/E0106",
    "inject_missing_lifetime": "E0597/E0515/E0106",
    "inject_immutable_mut_borrow": "E0596",
    "inject_move_out_of_reference": "E0507",
    "inject_async_send_failure": "async_send",
}

KNOWN_OPERATOR_NAMES = frozenset(OPERATORS)


def validate_operator_names(names: list[str]) -> str | None:
    """Return an error message for invalid operator names, else None."""
    unknown = sorted(set(names) - KNOWN_OPERATOR_NAMES)
    if unknown:
        return (
            "mutations must list known operators "
            f"{', '.join(sorted(KNOWN_OPERATOR_NAMES))}; unknown: {', '.join(unknown)}"
        )
    return None
