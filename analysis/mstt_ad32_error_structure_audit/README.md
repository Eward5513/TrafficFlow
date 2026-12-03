# Adaptive32 error-structure audit

This directory is an offline audit of saved Adaptive32 predictions. It does not
train and it does not use a GPU.

D is `state_aux_gate_adaptive32_projected_all_monitor`. A is `ad32_tsf_io_gate`.
B is `ad32_joint_obs_lower_projection`. A frequency enters only after the
scheduler marks it completed and the test predictions, metrics, and checkpoint
are on disk.

Per-sample arrays are on the data disk:

`training_results_3s/audits/mstt_ad32_error_structure_audit/samples/`

`REPORT.md` is the long analysis. `CONCLUSION.md` is the short one.
`qc.json` records the alignment checks.

```text
python3 -m analysis.mstt_ad32_error_structure_audit.run_audit
```
