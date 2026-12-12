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


def validate_layout(config) -> int:
    if not config["use_class_time_embedding"]:
        return 0
    required = {
        "time_layout": "tod_jointhour", "num_nodes": 1406, "input_window": 12,
        "steps_per_day": 288, "d_model": 96, "base_embedding_dim": 64,
        "class_time_dim": 24, "window_position_dim": 8,
        "value_embedding_dim": 32, "node_embedding_dim": 16,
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
    differences = {key: (config.get(key), value) for key, value in required.items() if config.get(key) != value}
    if differences:
        raise ValueError(f"ST24 + PE8 layout mismatch (got, expected): {differences}")
    if type(config["class_time_class_count"]) is not int or config["class_time_class_count"] not in (4, 5, 7):
        raise ValueError("ST24 requires a class count of 4, 5 or 7")
    return 32
