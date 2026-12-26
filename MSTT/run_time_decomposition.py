"""Read-only group names for analysis/mstt_time_decomposition/cpu_audit.py."""
FREQS = ("30min", "1h", "2h", "day")
GROUPS = (
    ("A", "tod_daytype", "state_aux_gate_tod8_daytype8_projected_all"),
    ("B", "hour_daytype", "state_aux_gate_hour8_daytype8_projected_all"),
    ("C", "joint_slot", "state_aux_gate_joint16_slot_projected_all"),
    ("D", "joint_hour", "state_aux_gate_joint16_hour_projected_all"),
    ("E", "tod_jointhour", "state_aux_gate_tod8_jointhour8_projected_all"),
)
