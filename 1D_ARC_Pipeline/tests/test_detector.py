import unittest

from arc1d.detector import ObjectDetector1D
from arc1d.primitives import Grid1D
from tests.llm_stub import StubLLMClient


class DetectorTest(unittest.TestCase):
    def test_detector_identifies_target_color(self) -> None:
        client = StubLLMClient(
            [
                '{"rule_type": "dominant_color", "description": "merge all color 7 pixels", "details": {"color": 7}}'
            ]
        )
        detector = ObjectDetector1D(openai_client=client)
        pairs = [
            ([0, 0, 7, 0], [0, 7, 7, 0]),
            ([0, 7, 0, 7], [0, 7, 7, 0]),
        ]
        detector.learn_from_pairs(pairs)
        grid = Grid1D([7, 0, 7, 0])
        objects = detector.detect(grid)
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].color(), 7)


if __name__ == "__main__":
    unittest.main()
