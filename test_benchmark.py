"""Small synthetic checks. No questionnaire files required."""
import unittest

import numpy as np
import pandas as pd

import benchmark as b


class PipelineChecks(unittest.TestCase):
    def test_cleaning(self):
        row = {'Age': 23, 'First sexual intercourse': 28, 'STDs': np.nan}
        result = b.clean_from_raw(pd.DataFrame([row, row]))
        self.assertEqual(len(result), 1)
        self.assertTrue(np.isnan(result.loc[0, 'Years sexually active']))
        self.assertEqual(result.loc[0, 'STD questionnaire missing'], 1)

    def test_constant_feature_and_flags(self):
        for size, expected in [(20, 42), (23, 45)]:
            train = np.zeros((10, size))
            model = b.GaussianQuantileMembership().fit(train)
            sample = np.zeros((1, size))
            sample[0, -1] = 1
            result = model.transform(sample)
            self.assertEqual(result.shape, (1, expected))
            np.testing.assert_allclose(result[0, :33], 1)
            np.testing.assert_allclose(model.sigmas_, 0.5)
            self.assertEqual(result[0, -1], 1)

    def test_feature_boundaries(self):
        self.assertEqual(len(b.RED), 13)
        excluded = {'Biopsy', 'Hinselmann', 'Schiller', 'Citology', 'Dx'}
        self.assertFalse(excluded.intersection(b.XCOLS))


if __name__ == '__main__':
    unittest.main()
