import unittest

from arc1d.library import FunctionLibrary
from arc1d.primitives import Grid1D, Object1D, Pixel1D


class LibraryTest(unittest.TestCase):
    def test_move_recolor_and_combine(self) -> None:
        library = FunctionLibrary()
        obj = Object1D([Pixel1D(1, 3), Pixel1D(2, 3)])
        move = library.get_function("move")
        recolor = library.get_function("recolor")
        combine = library.get_function("combine")
        shifted = move(obj, 1, "right")
        self.assertEqual(shifted.indices(), [2, 3])
        recolored = recolor(obj, 5)
        self.assertEqual(recolored.color(), 5)
        merged = combine(obj, obj)
        self.assertEqual(merged.length(), obj.length())

    def test_to_grid(self) -> None:
        library = FunctionLibrary()
        obj = Object1D([Pixel1D(0, 4), Pixel1D(1, 4)])
        to_grid = library.get_function("to_grid")
        grid = to_grid(obj, 5)
        self.assertIsInstance(grid, Grid1D)
        self.assertEqual(grid.to_colors()[:2], [4, 4])

    def test_compact(self) -> None:
        library = FunctionLibrary()
        obj = Object1D([Pixel1D(2, 7), Pixel1D(5, 7), Pixel1D(8, 7)])
        compact = library.get_function("compact")
        result = compact(obj, 1)
        self.assertEqual(result.indices(), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
