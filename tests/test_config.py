import unittest

from src import config


class ConfigTest(unittest.TestCase):
    def test_train_window(self):
        self.assertEqual(config.TRAIN_YEARS[0], config.TRAIN_FIRST_YEAR)
        self.assertEqual(config.TRAIN_YEARS[-1], config.TRAIN_LAST_YEAR)
        self.assertEqual(config.years_up_to(config.TRAIN_LAST_YEAR + 2)[-1], config.TRAIN_LAST_YEAR + 2)

    def test_api_years_are_after_training(self):
        self.assertTrue(all(y > config.TRAIN_LAST_YEAR for y in config.API_YEARS))

    def test_paths_are_absolute(self):
        for p in (config.RAW_DIR, config.CLEANED_DIR, config.DATASETS_DIR, config.MODELS_DIR, config.API_CACHE_DIR):
            self.assertTrue(p.is_absolute())


if __name__ == "__main__":
    unittest.main()
