#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path


EXPECT = {
    "abs18": "e51efea6f178c1ae5a790482044ed66cf8d4a350b7c4f46d28092c27c91581aa",
    "abs19": "f8c11b25730a35fcc3f797c604ee221eef50a4e63fe4d37b1afb261d81536727",
    "abs20": "2cba276dff4e2e3ed6f81f2a8d3a43cd9145d7b3b55048aa43cec9b8d7eddc10",
    "abs21": "ee4bbf64273df4cca075d24af1903b42083f128cd7521af9d3a39a19e785733e",
    "final": "8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a",
}


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def load(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def diffs(a, b):
    assert list(a.keys()) == list(b.keys()), "image-key order/set differs"

    out = []

    for key in a:
        aa = a[key]
        bb = b[key]

        assert len(aa) == len(bb), (
            key,
            len(aa),
            len(bb),
        )

        for idx, (x, y) in enumerate(zip(aa, bb)):
            if x != y:
                out.append(
                    {
                        "image": key,
                        "index": idx,
                        "before": x,
                        "after": y,
                    }
                )

    return out


def transition(d):
    return (
        d["before"].get("label"),
        d["after"].get("label"),
    )


def counts(root):
    c = Counter()

    for objs in root.values():
        for o in objs:
            c[o.get("label")] += 1

    return c


def serialization_candidates(obj):
    # Try common Python json.dump layouts used by competition builders.
    seen = set()

    for ensure_ascii in (False, True):
        for sort_keys in (False, True):
            for indent in (None, 2, 4):
                sep_options = [None]

                if indent is None:
                    sep_options += [
                        (",", ":"),
                        (",", ": "),
                        (", ", ": "),
                    ]

                for separators in sep_options:
                    kwargs = {
                        "ensure_ascii": ensure_ascii,
                        "sort_keys": sort_keys,
                        "indent": indent,
                    }

                    if separators is not None:
                        kwargs["separators"] = separators

                    s = json.dumps(obj, **kwargs)

                    for newline in ("", "\n"):
                        b = (s + newline).encode("utf-8")
                        h = sha_bytes(b)

                        if h in seen:
                            continue

                        seen.add(h)

                        yield kwargs, bool(newline), b, h


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--package-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--out",
        type=Path,
        default=None,
    )

    args = ap.parse_args()

    root = args.package_root.resolve()
    anchors = root / "replay" / "anchors"

    paths = {
        "abs18": anchors / "ABS18_K1004.json",
        "abs19": anchors / "ABS19_K1004.json",
        "abs20": anchors / "ABS20_K1004.json",
        "abs21": anchors / "ABS21_K1004.json",
        "final": anchors / "EXPECTED_FINAL_ADD21_REMOVE19_K1004.json",
    }

    print("=" * 100)
    print("FROZEN INPUT SHA GATES")
    print("=" * 100)

    for name, p in paths.items():
        actual = sha_file(p)
        expected = EXPECT[name]

        print(
            f"{name:8s}",
            "actual =", actual,
        )

        assert actual == expected, (
            name,
            actual,
            expected,
        )

    abs18 = load(paths["abs18"])
    abs19 = load(paths["abs19"])
    abs20 = load(paths["abs20"])
    abs21 = load(paths["abs21"])
    final = load(paths["final"])

    # --------------------------------------------------------------------------------------------
    # REMOVE19 = ABS18 -> ABS19 hotspot -> solar_panel transition
    # --------------------------------------------------------------------------------------------

    d19 = diffs(abs18, abs19)

    assert len(d19) == 2, len(d19)

    remove19 = [
        d for d in d19
        if transition(d) == ("hotspot", "solar_panel")
    ]

    add19 = [
        d for d in d19
        if transition(d) == ("solar_panel", "hotspot")
    ]

    assert len(remove19) == 1
    assert len(add19) == 1

    # --------------------------------------------------------------------------------------------
    # ADD21 = ABS20 -> ABS21 solar_panel -> hotspot transition
    # --------------------------------------------------------------------------------------------

    d21 = diffs(abs20, abs21)

    assert len(d21) == 2, len(d21)

    add21 = [
        d for d in d21
        if transition(d) == ("solar_panel", "hotspot")
    ]

    remove21 = [
        d for d in d21
        if transition(d) == ("hotspot", "solar_panel")
    ]

    assert len(add21) == 1
    assert len(remove21) == 1

    r19 = remove19[0]
    a21 = add21[0]

    print()
    print("=" * 100)
    print("RECOVERED FINAL COMPONENTS")
    print("=" * 100)

    print(
        "REMOVE19:",
        r19["image"],
        "obj_index=",
        r19["index"],
        transition(r19),
    )

    print(
        "ADD21:",
        a21["image"],
        "obj_index=",
        a21["index"],
        transition(a21),
    )

    assert (
        r19["image"],
        r19["index"],
    ) != (
        a21["image"],
        a21["index"],
    )

    # --------------------------------------------------------------------------------------------
    # Build requested final:
    #
    #   ABS18 + ADD21 + REMOVE19
    # --------------------------------------------------------------------------------------------

    candidate = copy.deepcopy(abs18)

    candidate[
        r19["image"]
    ][
        r19["index"]
    ] = copy.deepcopy(
        r19["after"]
    )

    candidate[
        a21["image"]
    ][
        a21["index"]
    ] = copy.deepcopy(
        a21["after"]
    )

    # Semantic exactness is the primary replay gate.
    assert candidate == final, (
        "Reconstructed candidate is not structurally identical "
        "to frozen final submission"
    )

    print()
    print("SEMANTIC_FINAL_REPLAY = PASS")

    c = counts(candidate)

    assert len(candidate) == 1392
    assert c["solar_panel"] == 64126
    assert c["crack"] == 53
    assert c["hotspot"] == 1004
    assert sum(c.values()) == 65183

    print(
        "COUNTS:",
        {
            "images": len(candidate),
            "objects": sum(c.values()),
            "solar_panel": c["solar_panel"],
            "crack": c["crack"],
            "hotspot": c["hotspot"],
            "anomaly": c["crack"] + c["hotspot"],
        },
    )

    # --------------------------------------------------------------------------------------------
    # Recover original JSON serialization if possible.
    # --------------------------------------------------------------------------------------------

    target_hash = EXPECT["final"]
    matched = None

    for kwargs, newline, raw, h in serialization_candidates(candidate):
        if h == target_hash:
            matched = (
                kwargs,
                newline,
                raw,
                h,
            )
            break

    if matched is None:
        print()
        print(
            "ERROR: semantic final replay passed, "
            "but original byte serialization was not recovered."
        )
        raise SystemExit(3)

    kwargs, newline, raw, h = matched

    out = args.out

    if out is None:
        out = (
            root
            / "replay"
            / "REPRODUCED_FINAL_SUBMISSION.json"
        )

    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    out.write_bytes(raw)

    print()
    print("=" * 100)
    print("BYTE-EXACT REPLAY")
    print("=" * 100)

    print("serialization =", kwargs)
    print("trailing_newline =", newline)
    print("output =", out)
    print("sha256 =", sha_file(out))

    assert sha_file(out) == target_hash

    print()
    print("BYTE_EXACT_FINAL_REPLAY = PASS")


if __name__ == "__main__":
    main()
