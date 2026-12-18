# Copyright 2022 The Ferric AI Project Developers
"""Interrupting runs, concurrent compiles, the cache and the command line."""

import os
import signal
import subprocess
import sys
import textwrap
import time
import uuid

import numpy as np
import pytest

import ferric
from conftest import GRASS


def _python(script: str, **kwargs) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ),
        **kwargs,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT")
def test_ctrl_c_interrupts_a_long_run(Grass):
    process = _python(
        f"""
        import sys, ferric
        Grass = ferric.compile_model({GRASS!r})
        model = Grass(grass_wet=True)
        print("ready", flush=True)
        try:
            model.weighted_sample(10**12, parallelism=2)
        except KeyboardInterrupt:
            print("interrupted", flush=True)
            sys.exit(0)
        sys.exit(1)
        """
    )
    assert process.stdout.readline().strip() == "ready"
    time.sleep(0.5)
    started = time.monotonic()
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert process.returncode == 0, err
    assert "interrupted" in out
    assert time.monotonic() - started < 5


def test_concurrent_compiles_of_one_model_both_succeed():
    code = GRASS.replace("name grass;", f"name grass;\n    // {uuid.uuid4()}")
    script = f"""
        import ferric
        Model = ferric.compile_model({code!r})
        print(Model._ferric_key, Model(grass_wet=True).sample(10, seed=1)["rain"].sum())
        """
    processes = [_python(script) for _ in range(3)]
    results = [p.communicate(timeout=600) for p in processes]
    for process, (out, err) in zip(processes, results):
        assert process.returncode == 0, err
    assert len({out for out, _ in results}) == 1


def test_statistics_match_their_definitions():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    log_w = np.array([0.0, 0.0, np.log(2.0), -np.inf])
    assert ferric.weighted_mean(values, log_w) == pytest.approx((1 + 2 + 6) / 4)
    mean = (1 + 2 + 6) / 4
    var = ((1 - mean) ** 2 + (2 - mean) ** 2 + 2 * (3 - mean) ** 2) / 4
    assert ferric.weighted_std(values, log_w) == pytest.approx(var**0.5)
    assert ferric.effective_sample_size(log_w) == pytest.approx(16 / 6)
    assert ferric.effective_sample_size([]) == 0.0
    assert ferric.effective_sample_size([-np.inf, -np.inf]) == 0.0
    assert ferric.effective_sample_size([np.inf, 0.0, np.inf]) == 2.0
    assert np.isnan(ferric.effective_sample_size([np.nan, 0.0]))
    with pytest.raises(ValueError, match="same length"):
        ferric.weighted_mean([1.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        ferric.weighted_mean([1.0], [-np.inf])


def test_to_arviz_keeps_rejection_samples_as_they_are(Grass):
    df = Grass(grass_wet=True).sample(300, seed=1)
    data = ferric.to_arviz(df)
    posterior = data["posterior"]
    np.testing.assert_array_equal(posterior["rain"].values[0], df["rain"].to_numpy())
    assert posterior.attrs["resampled"] == 0
    with pytest.raises(ValueError, match="only applies to weighted"):
        ferric.to_arviz(df, num_draws=10)


def test_to_arviz_warns_when_few_samples_carry_the_weight(Grass):
    df = Grass(grass_wet=True).weighted_sample(1_000, seed=1)
    df["log_weight"] = -np.inf
    df.loc[0, "log_weight"] = 0.0
    with pytest.warns(UserWarning, match="effective sample size"):
        ferric.to_arviz(df, seed=1)


def test_rust_dependencies_lists_ferrics_crates():
    deps = ferric.rust_dependencies()
    assert {"rand", "rand_distr", "nalgebra", "libm"} <= set(deps)


def test_prefetch_then_compile_offline(monkeypatch):
    ferric.prefetch()
    monkeypatch.setenv("CARGO_NET_OFFLINE", "true")
    code = GRASS.replace("name grass;", f"name grass;\n    // {uuid.uuid4()}")
    Model = ferric.compile_model(code)
    assert len(Model(grass_wet=True).sample(5)) == 5


def test_the_command_line(tmp_path):
    out = subprocess.run(
        [sys.executable, "-m", "ferric", "cache-dir"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert out == os.environ["FERRIC_CACHE_DIR"]
    env = dict(os.environ, FERRIC_CACHE_DIR=str(tmp_path / "empty"))
    (tmp_path / "empty" / "models").mkdir(parents=True)
    result = subprocess.run(
        [sys.executable, "-m", "ferric", "clear-cache"], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0
    assert not (tmp_path / "empty").exists()
    bad = subprocess.run(
        [sys.executable, "-m", "ferric", "prefetch", "--dependency", "nonsense"],
        capture_output=True, text=True,
    )
    assert bad.returncode != 0 and "NAME=VERSION" in bad.stderr


def test_the_offline_package_names_crates_it_lacks(monkeypatch, tmp_path):
    import ferric._compile as compile_module

    (tmp_path / "rand").mkdir()
    (tmp_path / "syn-1.0.109").mkdir()
    monkeypatch.setattr(compile_module, "_offline_vendor", lambda: tmp_path)
    with pytest.raises(ferric.CompileError, match="do not include `itoa`") as caught:
        ferric.compile_model(GRASS, dependencies={"itoa": "1", "rand": "0.8", "syn": "1"})
    assert "`rand`" not in str(caught.value)
    assert "`syn`" not in str(caught.value)
