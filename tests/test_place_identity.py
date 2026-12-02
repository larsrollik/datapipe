"""The identity check: a multi-brain run corroborates its scans rather than contradicting them."""

from __future__ import annotations

import pytest

from datapipe.place import Identity, _id_tokens, check_identity


def test_id_tokens_keeps_only_the_parts_that_name_an_animal():
    assert _id_tokens("HL_GPe_161_202") == {"161", "202"}
    assert _id_tokens("HL_t013_t017_FPOF10") == {"t013", "t017", "fpof10"}
    # words shared by every scan of a rig say nothing about which animal it is
    assert _id_tokens("HL_GPe_nameless") == set()
    # a second brain abbreviated to its number inherits the first one's prefix
    assert _id_tokens("HL_t101_102") == {"t101", "102", "t102"}


@pytest.mark.parametrize(
    ("recipe", "run"),
    [
        ("t013", "HL_t013_t017_FPOF10"),  # two brains, split per animal afterwards
        ("sample_161", "HL_GPe_161_202"),  # the cage number is the shared identifier
        ("T4", "HL_GPe_T4_T6"),
        ("T11", "HL_T11_T12_T14"),  # three brains in one run
        ("HL_GPe160", "HL_LM_L_R_GPe160_GPe174"),
        ("HL_t008_205", "HL_t008_205"),  # one brain: the names are simply equal
        ("t102", "HL_t101_102"),  # two brains, the second abbreviated to its number
    ],
)
def test_a_run_carrying_the_recipe_id_is_consistent(recipe, run):
    ident = Identity(recipe_id=recipe, acqlog_ids={run})
    assert ident.unreconciled == set()
    assert ident.internally_consistent


@pytest.mark.parametrize(
    ("recipe", "run"),
    [
        ("t013", "HL_s121_A323"),  # a different animal entirely
        ("t013", "HL_seq130"),  # 130 must not reconcile with t013 through a bare 13
        ("EJT38", "EJT48"),  # the mislabelling this check exists for
        ("t103", "HL_t101_102"),  # the abbreviation names t102, not t103
        ("t02", "HL_t101_02"),  # a different width is not the same identifier
        (
            "HL_GPe_nameless",
            "HL_GPe_other",
        ),  # no identifier in either: nothing to reconcile on
    ],
)
def test_a_run_naming_another_animal_stays_a_disagreement(recipe, run):
    ident = Identity(recipe_id=recipe, acqlog_ids={run})
    assert ident.unreconciled == {run}
    assert not ident.internally_consistent


def test_without_a_recipe_two_run_names_are_still_ambiguous():
    assert Identity(acqlog_ids={"HL_t013"}).internally_consistent
    ident = Identity(acqlog_ids={"HL_t013", "HL_t017"})
    assert not ident.internally_consistent
    assert ident.unreconciled == {"HL_t013", "HL_t017"}


def test_check_identity_still_refuses_the_wrong_subject_and_says_why():
    ident = Identity(recipe_id="t013", acqlog_ids={"HL_t013_t017_FPOF10"})
    problems = check_identity(ident, "t013_acute_m1102591_211", roster=None)
    assert len(problems) == 1
    assert "different animals" in problems[0]
    assert "disagrees with itself" not in problems[0]


def test_check_identity_accepts_the_subject_a_roster_relates_to_the_scan(tmp_path):
    roster = tmp_path / "roster.yaml"
    roster.write_text(
        "subjects:\n"
        "- lgcy_id: t013_acute_m1102591_211\n"
        "  src_names: [t013, HL_t013_t017_FPOF10]\n"
    )
    ident = Identity(recipe_id="t013", acqlog_ids={"HL_t013_t017_FPOF10"})
    assert check_identity(ident, "t013_acute_m1102591_211", roster=roster) == []
    # and the roster does not widen it to a subject it does not name
    assert check_identity(ident, "t017_acute_m1102265_213", roster=roster)


def test_a_scan_that_states_no_identity_is_refused():
    problems = check_identity(Identity(), "t013_acute_m1102591_211", roster=None)
    assert len(problems) == 1
    assert "states no sample identity" in problems[0]


def test_register_output_dir_overrides_the_composed_path(tmp_path):
    """The namespace files a registration as its own acquisition, not as <root>/<sample>/registration."""
    from datapipe.models.serialsection import SerialSectionSample
    from datapipe.register import plan_registration

    sample_dir = tmp_path / "t013_acute_m1102591_211__20261012_141941__serial_section"
    channel = sample_dir / "stitchedImages_100" / "3"
    channel.mkdir(parents=True)
    sample = SerialSectionSample(
        path=sample_dir,
        sample_id="t013",
        acq_datetime=None,
        voxel_um=(20.0, 1.983, 1.983),
        recipe_path=None,
        finished=True,
        stitched_dir=sample_dir / "stitchedImages_100",
        channels={"3": channel},
        downsampled_res={},
    )
    explicit = tmp_path / "derivative" / "t013__histology" / "t013__brainreg"

    assert plan_registration(sample).output_dir == sample_dir / "registration"
    assert plan_registration(sample, analysis_root=tmp_path / "a").output_dir == (
        tmp_path / "a" / sample_dir.name / "registration"
    )
    # explicit wins, and is taken verbatim rather than composed
    plan = plan_registration(sample, analysis_root=tmp_path / "a", output_dir=explicit)
    assert plan.output_dir == explicit


def test_output_state_separates_a_crashed_run_from_a_finished_one(tmp_path):
    """A skip is idempotence on a complete output and a hidden failure on a partial one."""
    from datapipe.register import REGISTRATION_OUTPUTS, output_state

    absent = tmp_path / "nothing"
    assert output_state(absent) == ("absent", list(REGISTRATION_OUTPUTS))

    # what the t013 crash left behind: the json, a log, and niftyreg/
    partial = tmp_path / "partial"
    (partial / "niftyreg").mkdir(parents=True)
    (partial / "brainreg.json").write_text("{}")
    (partial / "brainreg_2026-10-14_22-38-49.log").write_text("")
    state, missing = output_state(partial)
    assert state == "partial"
    assert "registered_atlas.tiff" in missing
    assert "brainreg.json" not in missing

    complete = tmp_path / "complete"
    complete.mkdir()
    for name in REGISTRATION_OUTPUTS:
        (complete / name).write_text("x")
    assert output_state(complete) == ("complete", [])

    # an empty directory is absent rather than partial: nothing ran, nothing to clear
    empty = tmp_path / "empty"
    empty.mkdir()
    assert output_state(empty)[0] == "absent"
