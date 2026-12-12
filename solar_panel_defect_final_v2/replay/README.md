# Final Submission Replay

The final valid competition artifact is reproduced from frozen, SHA-gated
final-stage anchors rather than from leaderboard state.

Frozen anchors:

- ABS18_K1004.json
- ABS19_K1004.json
- ABS20_K1004.json
- ABS21_K1004.json

The final candidate is:

    ABS18 + ADD21 + REMOVE19

`reproduce_final_submission.py` recovers the two transitions automatically:

- REMOVE19 is the unique `hotspot -> solar_panel` transition from ABS18 to ABS19.
- ADD21 is the unique `solar_panel -> hotspot` transition from ABS20 to ABS21.

It applies the complete target objects, not only the label, so associated
reason fields remain exactly aligned.

The script requires:

1. all frozen anchor SHA256 values to match;
2. the reconstructed Python object to be exactly equal to the frozen final;
3. counts to match;
4. original JSON byte serialization to be recovered;
5. output SHA256 to match the final competition artifact.

Run:

    python replay/reproduce_final_submission.py

Expected final SHA256:

    8e9ff4f4819474e8f785d6cd9a017f6cdb7171f0761649c9c0964cb59ddedf9a
