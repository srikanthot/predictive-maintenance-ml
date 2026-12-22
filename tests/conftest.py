import pytest

from predmaint.simulate import SimConfig, simulate

SMALL = SimConfig(n_assets=160, seed=3, failure_share=0.35, false_start_share=0.15)


@pytest.fixture(scope="session")
def fleet():
    return simulate(SMALL)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    from predmaint import report
    from predmaint.train import run, save

    result = run(SMALL)
    root = tmp_path_factory.mktemp("run")
    save(result, root / "artifacts", root / "reports")
    report.write(result.report, result.scored, result.threshold, root / "reports")
    return result, root
