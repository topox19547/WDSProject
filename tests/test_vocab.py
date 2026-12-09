import unittest

import pandas as pd

from src.data import vocab

# Behaviour of the three legacy dictionaries (clean_training_data / common / model_a_plus), frozen here.
LEGACY_NAME_TO_LABEL = {
    "Renault": "ALPINE", "Alpine": "ALPINE",
    "Force India": "ASTON MARTIN", "Racing Point": "ASTON MARTIN", "Aston Martin": "ASTON MARTIN",
    "Ferrari": "FERRARI", "Haas F1 Team": "HAAS F1 TEAM", "McLaren": "MCLAREN", "Mercedes": "MERCEDES",
    "Toro Rosso": "ALPHATAURI", "AlphaTauri": "ALPHATAURI", "RB": "ALPHATAURI",
    "Red Bull Racing": "RED BULL RACING",
    "Sauber": "ALFA ROMEO", "Alfa Romeo Racing": "ALFA ROMEO", "Alfa Romeo": "ALFA ROMEO",
    "Kick Sauber": "ALFA ROMEO", "Williams": "WILLIAMS",
}
LEGACY_SLUG_TO_LABEL = {
    "alpine": "ALPINE", "aston_martin": "ASTON MARTIN", "ferrari": "FERRARI", "haas": "HAAS F1 TEAM",
    "mclaren": "MCLAREN", "mercedes": "MERCEDES", "rb": "ALPHATAURI", "red_bull": "RED BULL RACING",
    "sauber": "ALFA ROMEO", "williams": "WILLIAMS",
}


class VocabTest(unittest.TestCase):
    def test_labels_match_legacy_mappings(self):
        for mapping in (LEGACY_NAME_TO_LABEL, LEGACY_SLUG_TO_LABEL):
            got = vocab.to_model_label(pd.Series(list(mapping)))
            self.assertEqual(list(got), list(mapping.values()))

    def test_new_teams(self):
        self.assertEqual(vocab.constructor_slug("Audi"), "sauber_audi")
        self.assertEqual(vocab.constructor_slug("Racing Bulls"), "rb")
        self.assertEqual(vocab.constructor_slug("Cadillac"), "cadillac")
        labels = vocab.to_model_label(pd.Series(["Audi", "Racing Bulls", "Cadillac", "Brand New Team", None]))
        self.assertEqual(list(labels), ["ALFA ROMEO", "ALPHATAURI", "CADILLAC", "BRAND NEW TEAM", "UNKNOWN"])

    def test_labels_are_idempotent_and_case_insensitive(self):
        labels = vocab.to_model_label(pd.Series(["ALFA ROMEO", "red bull racing", "RED_BULL", "Haas"]))
        self.assertEqual(list(labels), ["ALFA ROMEO", "RED BULL RACING", "RED BULL RACING", "HAAS F1 TEAM"])

    def test_ids_and_labels_are_unique(self):
        ids = [c.id for c in vocab.CONSTRUCTORS]
        labels = [c.label for c in vocab.CONSTRUCTORS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(labels), len(set(labels)))

    def test_driver_aliases(self):
        names = pd.Series(["Andrea Kimi Antonelli", "Alex Albon", "Nico Hülkenberg", None])
        self.assertEqual(
            list(vocab.normalize_driver_name(names)),
            ["KIMI ANTONELLI", "ALEXANDER ALBON", "NICO HULKENBERG", "UNKNOWN"],
        )


if __name__ == "__main__":
    unittest.main()
