"""Every result number in the README and the report, recomputed from the committed per-flight files."""
import json
from pathlib import Path

import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1] / "results"
EV = ["intrusion_events", "restricted_area_events", "sector_exit_events"]


def clean(d):
    return (d.waypoint_reached > 0.5) & (d[EV].sum(axis=1) == 0)


def test_official_single_agent():
    d = pd.read_csv(R / "official_sa_seed42.csv")
    assert len(d) == 1000 and int(clean(d).sum()) == 892 and int(d.waypoint_reached.sum()) == 1000
    assert [int(d[k].sum()) for k in EV] == [116, 3, 0]
    assert round(d.intrusion_time.mean(), 3) == 4.346 and round(d.time_in_restricted_area.mean(), 3) == 0.261
    assert round(d.flight_time.mean(), 1) == 909.0


def test_official_multi_agent():
    d = pd.read_csv(R / "official_ma_seed42.csv")
    assert len(d) == 10000 and d.episode.nunique() == 1000
    assert int(clean(d).sum()) == 9955 and int(d.waypoint_reached.sum()) == 10000
    assert [int(d[k].sum()) for k in EV] == [0, 56, 0]
    assert round(d.flight_time.mean(), 2) == 886.89


def test_both_tracks_fly_the_official_scenarios():
    sa, ma = (pd.read_csv(R / f"official_{t}_seed42.csv") for t in ("sa", "ma"))
    assert sa.scenario_hash.nunique() == 1000 and ma.groupby("episode").scenario_hash.nunique().eq(1).all()


UNSEEN = [510511, 662607, 299792, 602214, 137035]
MA = {"final": [96.63, 95.53, 96.34, 96.36, 95.97]}
SA = {"final": [829, 842, 845, 848, 832]}


@pytest.mark.parametrize("net", MA)
def test_multi_agent_unseen_seeds(net):
    got = [round(100 * clean(pd.read_csv(R / "unseen_seeds" / f"ma_{net}_seed{s}.csv")).mean(), 2) for s in UNSEEN]
    assert got == MA[net]


@pytest.mark.parametrize("net", SA)
def test_single_agent_unseen_seeds(net):
    got = [int(clean(pd.read_csv(R / "unseen_seeds" / f"sa_{net}_seed{s}.csv")).sum()) for s in UNSEEN]
    assert got == SA[net]


def test_unseen_means_quoted_in_the_report():
    assert round(sum(MA["final"]) / 5, 2) == 96.17
    assert round(sum(SA["final"]) / 5, 1) == 839.2
