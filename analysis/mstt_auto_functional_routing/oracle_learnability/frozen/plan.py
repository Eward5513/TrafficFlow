"""The fixed main experiment. Legacy LODO has a separate grid and selection."""
from .store import METHODS, PROTOCOL


def classifier_plan():
    return dict(protocol=PROTOCOL, seed=42, inputs=["mean96"], transformation="none",
                train="all train42 in manifest order", validation="all validation42..46",
                label="production", weighting="none", objective="CE x 1", decision="argmax, exact tie -> 0",
                priority=METHODS, selection=["best_balanced_accuracy", "best_inflow_mae"],
                min_delta=dict(balanced_accuracy=.0001, inflow_mae=.00001), maximum=50,
                neural=dict(batch_size=16384, optimizer="Adam", lr=.001, weight_decay=.0001,
                            minimum=10, patience=8, step=1,
                            mlp96="Linear(96,16), SiLU, Linear(16,2)", linear96="Linear(96,2)"),
                tree=dict(minimum=20, patience=3, step=5,
                          parameters=dict(loss="log_loss", learning_rate=.1, max_depth=4, max_leaf_nodes=15,
                                          min_samples_leaf=500, max_bins=128, l2_regularization=1.,
                                          class_weight=None, categorical_features=None, random_state=42,
                                          warm_start=True, early_stopping=False, validation_fraction=None)),
                degenerate_target="train constant, no binary fit", single_validation="inflow only",
                patience="both defined monitors stale against independent cumulative anchors, earliest exact best",
                calibration="train majority, validation fixed, blend grid 0:.05:1, validation gap q75")
