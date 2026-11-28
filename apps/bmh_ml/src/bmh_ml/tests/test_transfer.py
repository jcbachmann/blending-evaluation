import json

import numpy as np
import pytest

from bmh_ml.datasets.generators import random_depositions, random_materials
from bmh_ml.datasets.manifest import Dataset
from bmh_ml.evaluation import transfer as transfer_module
from bmh_ml.evaluation.transfer import (
    TransferConfig,
    get_front_metrics,
    get_hypervolume,
    get_reference_front,
    get_simulator_run_metrics,
    optimize_model,
    run_transfer_test,
)
from bmh_ml.models.registry import create_model

REFERENCE = np.array([[0.1, 10.0], [0.2, 5.0], [0.4, 3.0]])
SMALL_TRANSFER = TransferConfig(seeds=(1, 2), population_size=6, evaluations=12, repeats=2, reference_set="T1", n_jobs=1)


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("BMH_ML_STORE", str(tmp_path / "store"))
    return tmp_path / "store"


def make_reference_dataset(n: int = 6, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    deposition = random_depositions(n, rng)
    y = np.vstack([REFERENCE, REFERENCE[: n - len(REFERENCE)] + 1])  # the rows after the front are dominated
    return Dataset(name="ref", generator="test", seed=seed, repeats=2, material=random_materials(1, rng), deposition=deposition, y=y)


def test_fronts_and_hypervolumes_keep_the_values_of_pymoo():
    from bmh.helpers.fronts import get_nondominated
    from pymoo.indicators.hv import HV
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    from bmh_ml.evaluation.chevron import get_chevron_hypervolume

    rng = np.random.default_rng(0)
    for _ in range(20):
        objectives = np.round(rng.random((int(rng.integers(2, 60)), 2)) * 2, 1)  # with ties and duplicates
        assert get_nondominated(objectives).tolist() == np.sort(NonDominatedSorting().do(objectives, only_non_dominated_front=True)).tolist()
        relative = objectives[np.all(objectives < 1, axis=1)]
        assert get_chevron_hypervolume(objectives) == pytest.approx(float(HV(ref_point=np.ones(2))(relative)) if len(relative) else 0.0)
        reference = rng.random((5, 2))
        points = transfer_module.normalize(objectives, reference)
        points = points[np.all(points < transfer_module.REFERENCE_POINT, axis=1)]
        expected = float(HV(ref_point=np.full(2, transfer_module.REFERENCE_POINT))(points)) if len(points) else 0.0
        assert get_hypervolume(objectives, reference) == pytest.approx(expected)


def test_the_reference_front_scores_one_and_worse_or_better_fronts_are_told_apart():
    assert get_front_metrics(REFERENCE, REFERENCE) == pytest.approx({"hv_ratio": 1.0, "igd_plus": 0.0})

    worse = get_front_metrics(REFERENCE * 1.05, REFERENCE)
    better = get_front_metrics(REFERENCE * 0.95, REFERENCE)
    assert worse["hv_ratio"] < 1 < better["hv_ratio"]
    assert worse["igd_plus"] > 0
    assert better["igd_plus"] == 0
    assert get_front_metrics(REFERENCE * 10, REFERENCE)["hv_ratio"] == 0  # beyond the reference point


def test_the_share_of_the_improvement_over_chevron_does_not_depend_on_the_span_of_the_reference_front():
    pytest.importorskip("pymoo")
    from bmh_ml.evaluation.transfer import get_transfer_metrics

    chevron = np.array([1.0, 1.0])
    reference = np.array([[0.5, 0.9], [0.52, 0.5]])  # spans only 0.02 in F1, as several real reference fronts do
    slightly_worse = reference + np.array([0.03, 0.0])
    seeds = np.array([1, 2])

    own = get_transfer_metrics(seeds, reference, reference, reference, chevron)
    worse = get_transfer_metrics(seeds, slightly_worse, slightly_worse, reference, chevron)

    assert own["chevron_hv_ratio"] == pytest.approx(1.0)
    assert worse["hv_ratio"] == 0.0  # normalized to the narrow front, 0.03 worse in F1 is outside the counted box
    assert worse["chevron_hv_ratio"] == pytest.approx(0.227 / 0.242, rel=1e-3)  # but it reaches 94 % of the improvement over Chevron
    assert worse["chevron_hv_ratio_run_min"] <= worse["chevron_hv_ratio_run_mean"]


def test_the_reference_front_is_the_non_dominated_part_of_the_reference_set():
    assert np.array_equal(get_reference_front(make_reference_dataset()), REFERENCE)


def test_simulator_runs_are_judged_by_the_labels_of_the_reference_set(tmp_path):
    reference = make_reference_dataset()
    best, dominated = tmp_path / "best.json", tmp_path / "dominated.json"
    best.write_text(json.dumps({"variables": reference.deposition[:3].tolist()}))
    dominated.write_text(json.dumps({"variables": reference.deposition[3:].tolist()}))

    metrics = get_simulator_run_metrics([best, dominated], reference, chevron=np.array([0.3, 6.0]))

    assert metrics["hv_ratio"][0] == pytest.approx(1)
    assert metrics["hv_ratio"][1] < 1
    assert metrics["chevron_beaten_rate"][0] == pytest.approx(1 / 3)  # only (0.2, 5) beats (0.3, 6) in both
    assert metrics["chevron_beaten_rate"][1] == 0
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"variables": random_depositions(1, np.random.default_rng(9)).tolist()}))
    with pytest.raises(ValueError, match="not in the reference"):
        get_simulator_run_metrics([unknown], reference, chevron=np.array([0.3, 6.0]))


def test_the_transfer_test_optimizes_the_model_and_simulates_what_it_finds(monkeypatch):
    pytest.importorskip("sklearn")
    # The made-up reference front must beat Chevron, which depends on the Chevron variant and on F2's ideal stockpile rule
    monkeypatch.setattr(transfer_module, "get_chevron_objectives", lambda *_args, **_kwargs: np.array([0.5, 12.0]))
    reference = make_reference_dataset()
    rng = np.random.default_rng(1)
    x = random_depositions(50, rng)
    model = create_model("ridge")
    model.fit(x, np.column_stack([x[:, 0] / 100, x[:, -1]]), x, np.column_stack([x[:, 0] / 100, x[:, -1]]), seed=0)

    result = run_transfer_test(model, "S1", reference, SMALL_TRANSFER)

    assert len(result.deposition) == len(result.simulated) == len(result.seed)
    assert set(result.seed) == {1, 2}
    assert result.simulated_sd is not None
    assert np.allclose(result.predicted, model.predict(result.deposition))
    assert result.chevron is not None
    assert result.metrics["chevron_F1"] == result.chevron[0]
    names = ("hv_ratio", "hv_ratio_run_mean", "igd_plus", "predicted_hv_ratio", "negative_rate", "F1/bias", "F2/rmse", "optimize_seconds")
    for name in (*names, "chevron_hv", "chevron_beaten_rate", "chevron_best_F2", "reference_chevron_hv", "chevron_hv_run_mean", "chevron_hv_ratio"):
        assert np.isfinite(result.metrics[name]), name
    assert result.metrics["solutions"] == len(result.deposition)


def test_the_fronts_do_not_depend_on_the_number_of_workers():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    x = random_depositions(50, rng)
    y = np.column_stack([x[:, 0] / 100, x[:, -1]])
    model = create_model("ridge")
    model.fit(x, y, x, y, seed=0)
    material = random_materials(1, rng)

    one = optimize_model(model, "S1", material, (1, 2), population_size=6, evaluations=12, workers=1)
    two = optimize_model(model, "S1", material, (1, 2), population_size=6, evaluations=12, workers=2)

    for first, second in zip(one, two, strict=True):
        assert np.allclose(first, second)


def test_the_simulator_baseline_is_scored_like_a_model():
    from bmh_ml.evaluation.transfer import run_simulator_baseline

    reference = make_reference_dataset()

    result = run_simulator_baseline(reference, TransferConfig(seeds=(1, 2), population_size=6, evaluations=18, repeats=2, n_jobs=1))

    assert set(result.seed) == {1, 2}
    assert result.predicted.shape == result.simulated.shape
    assert np.all(result.predicted >= 0)  # the optimizer saw real simulations
    for name in ("hv_ratio", "hv_ratio_run_mean", "chevron_beaten_rate", "chevron_hv", "F2/bias"):
        assert np.isfinite(result.metrics[name]), name


def test_the_transfer_test_runs_per_material_and_averages():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    materials = random_materials(2, rng)
    parts = [make_reference_dataset(seed=i) for i in range(2)]
    reference = Dataset(
        name="two",
        generator="test",
        seed=0,
        repeats=2,
        material=np.vstack([np.repeat(m[None, :], len(p), axis=0) for m, p in zip(materials, parts, strict=True)]),
        deposition=np.vstack([p.deposition for p in parts]),
        y=np.vstack([p.y for p in parts]),
    )
    x = random_depositions(60, rng)
    features = np.hstack([np.repeat(materials[:1], 60, axis=0), x])
    model = create_model("ridge")
    model.fit(features, np.column_stack([x[:, 0] / 100, x[:, -1]]), features, np.column_stack([x[:, 0] / 100, x[:, -1]]), seed=0)

    result = run_transfer_test(model, "S2", reference, TransferConfig(seeds=(1,), population_size=6, evaluations=12, repeats=2, n_jobs=1))

    assert result.metrics["materials"] == 2
    assert result.material_index is not None
    assert result.chevron is not None
    assert set(result.material_index) == {0, 1}
    assert result.chevron.shape == (2, 2)
    assert result.metrics["hv_ratio_material_min"] <= result.metrics["hv_ratio"]
