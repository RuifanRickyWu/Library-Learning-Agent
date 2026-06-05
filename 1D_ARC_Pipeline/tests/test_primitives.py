import unittest

from arc1d.primitives import Grid1D, Object1D, Pixel1D


class PrimitivesTest(unittest.TestCase):
    def test_pixel_validation(self) -> None:
        pixel = Pixel1D(0, 3)
        self.assertEqual(pixel.index, 0)
        self.assertEqual(pixel.color, 3)
        with self.assertRaises(ValueError):
            Pixel1D(-1, 0)
        with self.assertRaises(ValueError):
            Pixel1D(1, -2)

    def test_object_shift_and_recolor(self) -> None:
        obj = Object1D([Pixel1D(1, 7), Pixel1D(3, 7)])
        shifted = obj.shift(2)
        self.assertEqual(shifted.indices(), [3, 5])
        recolored = obj.recolor(2)
        self.assertTrue(all(pixel.color == 2 for pixel in recolored.pixels))

    def test_grid_objects_and_replace(self) -> None:
        grid = Grid1D([0, 5, 5, 0, 3])
        objects = grid.objects()
        self.assertEqual(len(objects), 2)
        rebuilt = grid.replace_objects(objects)
        self.assertEqual(rebuilt.to_colors(), [0, 5, 5, 0, 3])


if __name__ == "__main__":
    unittest.main()
