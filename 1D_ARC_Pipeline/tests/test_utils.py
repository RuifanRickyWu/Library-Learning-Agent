import tempfile
import unittest
from pathlib import Path

from arc1d.primitives import Object1D, Pixel1D
from arc1d.utils import deserialize_objects, grid_key, results_file_path, serialize_object


class UtilsTest(unittest.TestCase):
    def test_grid_key_and_object_serialization(self) -> None:
        colors = [0, 1, 1, 0]
        key = grid_key(colors)
        self.assertEqual(key, "0 1 1 0")

        obj = Object1D([Pixel1D(1, 3), Pixel1D(2, 3)])
        serialized = serialize_object(obj)
        restored = deserialize_objects([serialized])[0]
        self.assertEqual(restored.indices(), obj.indices())

    def test_results_file_path(self) -> None:
        dataset_path = Path("data/1D_ARC/1d_denoising_1c/1d_denoising_1c_40.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            target = results_file_path(dataset_path, Path(tmpdir), "component.json")
            self.assertTrue(target.parent.exists())
            self.assertEqual(target.name, "component.json")


if __name__ == "__main__":
    unittest.main()
