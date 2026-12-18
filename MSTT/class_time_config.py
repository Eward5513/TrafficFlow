"""Configuration shared by the Stage 2 model and saved identities."""

CLASS_TIME_DEFAULTS = {
    "use_class_time_embedding": False,
    "class_time_class_count": 0,
    "class_time_dim": 24,
    "window_position_dim": 8,
    "class_time_version": "",
    "class_time_frequency": "",
    "class_time_preprocess": "",
    "class_time_manifest_sha256": "",
    "class_time_ids_sha256": "",
    "class_time_ids_array_sha256": "",
    "class_time_source_run_id": "",
    "class_time_source_checkpoint_sha256": "",
    "class_time_source_nid_sha256": "",
    "class_time_config_sha256": "",
    "class_time_init_seed": 42,
    "window_position_init_seed": 43,
}


def stage_widths(width):
    if width == 80:
        return dict(d_model=80, base_embedding_dim=56, node_embedding_dim=16, class_time_dim=16)
    if width not in (96, 112):
        raise ValueError(f"unsupported Stage 2 width {width}")
    return dict(d_model=width, base_embedding_dim=width-32, node_embedding_dim=width-80)


def channels(config):
    widths = dict(value=config["value_embedding_dim"], node=config["node_embedding_dim"],
                  tod=8, joint_hour=8, class_time=config["class_time_dim"],
                  window_position=config["window_position_dim"])
    if config["time_layout"] == "tod_only":
        del widths["joint_hour"]
    slices = {}
    start = 0
    for name, size in widths.items():
        slices[name] = [start, start + size]
        start += size
    return widths, slices


def parameter_total(config):
    # Independent shape check against the actual parameters counted on the model.
    d = config["d_model"]
    value = 4 * (2*8 + 9*8) + 3*32 + 33*32
    tables = 1406*config["node_embedding_dim"] + 288*8
    if config["time_layout"] == "tod_jointhour":
        tables += 48*8
    tail = config["class_time_class_count"]*48*config["class_time_dim"] + 12*8
    attention = 2 * (4*d*d + 2*(d//4))
    norms_and_ffn = 4*d + 3*d*176
    head = 12*d*4 + 4
    projection = (d+4+1)*32 + 33*4
    return value + tables + tail + attention + norms_and_ffn + head + projection


def validate_layout(config) -> int:
    if not config["use_class_time_embedding"]:
        return 0
    required = {
        "time_layout": "tod_only" if config["d_model"] == 80 else "tod_jointhour",
        "num_nodes": 1406, "input_window": 12, "steps_per_day": 288,
        "window_position_dim": 8, **stage_widths(config["d_model"]),
        "value_embedding_dim": 32,
        "tod_embedding_dim": 0, "dow_embedding_dim": 0, "use_tod": False, "use_dow": False,
        "embedding_fusion": "concat", "embedding_dropout_scope": "base",
        "value_embedding_mode": "state_aux_gate", "use_node_embedding": True,
        "use_adaptive_embedding": False, "adaptive_embedding_dim": None,
        "adaptive_embedding_fusion": "concat", "adaptive_embedding_index_mode": "relative_position",
        "fixed_zero_tail_dim": 0, "use_inflow_statistics_embedding": False,
        "road_class_routing_enabled": False, "road_class_expert_value": False,
        "road_class_expert_ffn": False, "road_class_expert_head": False,
        "pretrain_id_axis": "none", "staged_id_stage": "none", "tsf_io_gate": False,
        "tsf_mode": "shared", "joint_obs_lower_bound": False,
        "conservation_mode": "projected", "num_layers": 1, "num_heads": 4,
        "temporal_num_heads": None, "spatial_num_heads": None, "attention_head_dim": None,
        "ffn_hidden_dim": 176, "spatial_attention": "global", "spatial_chunk_size": 64,
        "spatial_checkpoint": True, "use_qk_norm": True, "use_rope": True,
        "projection_mlp_hidden_dim": 32, "use_edge_type_bias": False, "use_gated_attention": False,
    }
    required.setdefault("class_time_dim", 24)
    differences = {key: (config.get(key), value) for key, value in required.items() if config.get(key) != value}
    if differences:
        raise ValueError(f"ST + PE8 layout mismatch (got, expected): {differences}")
    allowed = (4, 5) if config["d_model"] in (80, 112) else (4, 5, 7)
    if type(config["class_time_class_count"]) is not int or config["class_time_class_count"] not in allowed:
        raise ValueError(f"ST requires a class count in {allowed}")
    return config["class_time_dim"] + config["window_position_dim"]
