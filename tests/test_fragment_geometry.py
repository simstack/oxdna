import copy

import numpy as np
import pytest

from oxdna.part2_umbrella.prepare_fragment import cut
from oxdna.testing.yls6 import example_dir, yls6_production_settings
from oxdna.util.oxdna_io import (COMPLEMENT, apply_sequences, hb_distance, junction_geometry, read_configuration,
                                read_topology, sticky_ids)


def yls6_geometry():
    settings = yls6_production_settings()
    data = example_dir()
    top = read_topology(data / "YLs6.top")
    apply_sequences(settings, top)
    box, conf = read_configuration(data / "YLs6.dat")
    return settings, top, box, conf


def test_original_yls6_geometry_selects_the_complementary_strands_and_cuts():
    settings, top, box, conf = yls6_geometry()

    geo = junction_geometry(settings, top, conf, box)
    strands, _, _, _, _ = cut(settings, top, conf, box, geo)

    assert geo["duplex_b_strand"] == 5
    assert "".join(top["base"][strands[3]]) == "".join(
        COMPLEMENT[base] for base in reversed("".join(top["base"][strands[2][6:]])))


def test_closest_unrelated_strand_does_not_replace_partner_b():
    settings, top, box, conf = yls6_geometry()
    conf = conf.copy()
    _, b_ids = sticky_ids(settings, top)
    b_strand = top["strands"][settings["partner_b"]["sticky_strand"]]
    b_probe = b_strand[len(b_ids) + 1]
    a_terminal = top["base"][b_strand[len(b_ids)]]
    distractors = [
        nucleotide
        for strand_id in settings["partner_a"]["strands"]
        if strand_id != settings["partner_a"]["sticky_strand"]
        for nucleotide in top["strands"][strand_id]
        if top["base"][nucleotide] == COMPLEMENT[top["base"][b_probe]]
        and COMPLEMENT[top["base"][top["strands"][strand_id][-1]]] == a_terminal
    ]
    assert distractors
    distractor = distractors[0]
    probe_hb = conf[b_probe, :3] + 0.4 * conf[b_probe, 3:6]
    conf[distractor, :3] = probe_hb - 0.4 * conf[distractor, 3:6]

    geo = junction_geometry(settings, top, conf, box)
    strands, _, _, _, _ = cut(settings, top, conf, box, geo)

    assert geo["duplex_b_strand"] == 5
    assert len(strands[3]) == settings["umbrella"]["duplex_bp_b"]


def test_noncomplementary_or_too_short_configured_partner_is_rejected():
    settings, top, box, conf = yls6_geometry()
    top["base"][top["strands"][5][-1]] = "A"

    with pytest.raises(ValueError, match="duplex b: no complementary partner strand"):
        junction_geometry(settings, top, conf, box)

    settings, top, box, conf = yls6_geometry()
    top["strands"][5] = top["strands"][5][:11]
    with pytest.raises(ValueError, match="strand 5 has only 11 bases, needs 12"):
        junction_geometry(settings, top, conf, box)

    settings, top, box, conf = yls6_geometry()
    settings["umbrella"]["duplex_bp_b"] = len(top["strands"][5]) + 1
    with pytest.raises(ValueError, match="duplex b: sticky strand has fewer"):
        junction_geometry(settings, top, conf, box)


def test_distant_true_partner_is_still_identified_and_distance_is_retained():
    settings, top, box, conf = yls6_geometry()
    conf = conf.copy()
    conf[top["strand"] == 5, :3] += np.array([8.0, 0.0, 0.0])
    b_ids = top["strands"][settings["partner_b"]["sticky_strand"]]
    registered_partner = top["strands"][5][-2]

    geo = junction_geometry(settings, top, conf, box)

    assert geo["duplex_b_strand"] == 5
    assert geo["duplex_b_distance"] == pytest.approx(hb_distance(conf, box, b_ids[7], registered_partner))
    assert geo["duplex_b_distance"] >= 0.75


def test_two_junction_bases_are_used_without_umbrella_settings():
    settings, top, box, conf = yls6_geometry()
    settings = copy.deepcopy(settings)
    settings.pop("umbrella")

    geo = junction_geometry(settings, top, conf, box)

    assert geo["duplex_b_strand"] == 5