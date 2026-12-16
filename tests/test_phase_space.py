import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from validate_injector import plot_phase_space


class PhaseSpacePlotTest(unittest.TestCase):
    def test_both_codes_share_each_axis(self):
        bmad = np.arange(12, dtype=float).reshape(2, 6)
        cheetah = bmad + 20
        with patch("matplotlib.figure.Figure.savefig"), patch("matplotlib.pyplot.close"):
            plot_phase_space("unused.png", bmad, cheetah)
            fig = plt.gcf()
        try:
            self.assertEqual(len(fig.axes), 3)
            for axis, (x, y) in zip(fig.axes, ((0, 1), (2, 3), (4, 5))):
                self.assertEqual(len(axis.collections), 2)
                np.testing.assert_array_equal(
                    axis.collections[0].get_offsets(), bmad[:, [x, y]]
                )
                np.testing.assert_array_equal(
                    axis.collections[1].get_offsets(), cheetah[:, [x, y]]
                )
                self.assertEqual(
                    [collection.get_label() for collection in axis.collections],
                    ["Bmad", "Cheetah"],
                )
                self.assertLess(axis.get_xlim()[0], bmad[:, x].min())
                self.assertGreater(axis.get_xlim()[1], cheetah[:, x].max())
                self.assertLess(axis.get_ylim()[0], bmad[:, y].min())
                self.assertGreater(axis.get_ylim()[1], cheetah[:, y].max())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
