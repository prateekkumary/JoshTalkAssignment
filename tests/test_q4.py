from unittest import TestCase

from joshtalks_assignment.q4_lattice import build_model_specific_lattice, score_against_lattice


class Q4LatticeTest(TestCase):
    def test_consensus_substitution_becomes_valid_alternative(self) -> None:
        reference = "उसने चौदह किताबें खरीदीं"
        peers = [
            "उसने 14 किताबें खरीदीं",
            "उसने 14 किताबें खरीदीं",
            "उसने चौदह पुस्तकें खरीदीं",
            "उसने 14 किताबें खरीदी",
        ]
        lattice = build_model_specific_lattice(reference, peers)
        alternatives = [alt for bin_ in lattice for alt in bin_.alternatives]
        self.assertIn(("14",), alternatives)

    def test_lattice_reduces_penalty_for_consensus_variant(self) -> None:
        reference = "उसने चौदह किताबें खरीदीं"
        peers = [
            "उसने 14 किताबें खरीदीं",
            "उसने 14 किताबें खरीदीं",
            "उसने चौदह किताबें खरीदी",
            "उसने 14 किताबें खरीदी",
        ]
        score = score_against_lattice("उसने 14 किताबें खरीदीं", reference, peers)
        self.assertLess(score, 0.25)
