"""CPU replay of two fixed H1 test panels. No model or training imports."""

MODULE = "mstt_h1_same_window"
GENERATION = "v1"
FREQ = ("30min", "1h", "2h", "day")
SEEDS = list(range(42, 47))
DAYS = [f"2023_04_{d}" for d in range(26, 31)]
CHANNELS = ["inflow", "outflow", "accumulation_start", "accumulation_end"]
INPUTS = CHANNELS + ["average_speed_raw", "speed_observation_count"]
KEY = "p5_p15"
PHYSICAL = "independent_fcd_v1"
BASE = "v1_timeeh1_20261226T1616_55ff3d21a"
PRIMARY = "mean_validation_inflow_mae"
S_MODE = dict(target_mode="next-observed-step", forecast_horizon=1, forecast_sample_protocol="base_h1",
              forecast_input_source="partial_observation", reconstructor_run_id="")
S = "staeh1_20261227T0358_606982a69"
B = "fourh1_261228T1257_93a5407"
SOURCES = {
    "S": dict(batch=S, module="staeformer_forecast_h1", branch="exp/mstt-baseline",
              report_commit="801e33de2db90294dbf3c98ce79c10b76948f934",
              key="73054df6f5d9312f8f8d705d126d7e639dbe108f23ce5d4edb777f0edef7c192"),
    "B": dict(batch=B, module="mstt_four_h1", branch="exp/mstt-forecast",
              report_commit="8fe9af24ff3ccb31b585b8cfd95eba8be9c563f0",
              key="bc60c94ae86ec9b9355e5091e04c4250dd53237103e4eb6758b60f11f578d7e3"),
}
# One-based published epochs, then the original panel MAE rounded by each v1 report.
PUBLISHED = {
    "30min": (32, 82, "2.626314", "2.658272"),
    "1h": (32, 92, "2.674869", "2.670377"),
    "2h": (47, 82, "2.649525", "2.628539"),
    "day": (21, 83, "2.842471", "2.547823"),
}
S_KEYS = dict(zip(FREQ, (
    "c682d52cfec2576dc23f149592c672b0962b8efcac736d62a57343985593be71",
    "4f6d3a59b7e4b073f786c29baf9114a241205d6f0865b79e6359870ad1b5456e",
    "dbb757bb4defb58c9a78d5baf86fa4cf9a7947d9cc4768417d25d52e454f26b1",
    "6a7b3f7e7bb92a076cd2bd65ee051c2366b762505a7b1d6dd67fa75b4fc96868",
)))


def dataset(f):
    return f"variable_{f}_{KEY}"
