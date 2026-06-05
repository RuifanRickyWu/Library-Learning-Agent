import unittest
from collections import OrderedDict

from arc1d.data_loader import load_dataset
from arc1d.executor import Executor
from arc1d.library import FunctionLibrary, TypedFunction
from arc1d.nl_function import NLFunction
from arc1d.plan import Plan
from arc1d.primitives import Grid1D, Object1D, Pixel1D
from tests.llm_stub import StubLLMClient


class EndToEndTest(unittest.TestCase):
    def test_pipeline(self) -> None:
        dataset = load_dataset("data/1D_ARC/1d_denoising_1c/1d_denoising_1c_40.json")
        library = FunctionLibrary()
        library.add_function(
            TypedFunction(
                "detect_primary_object_1d_denoising_1c_40",
                ["grid"],
                "object",
                lambda grid: Object1D([Pixel1D(pixel.index, pixel.color) for pixel in grid if pixel.color != 0])
                if any(pixel.color != 0 for pixel in grid)
                else Object1D([]),
            ),
            NLFunction(
                name="detect_primary_object_1d_denoising_1c_40",
                input_types=["grid"],
                output_type="object",
                description="Return the first detected object.",
            ),
        )

        plan = Plan()
        plan.add_nl_function(
            NLFunction(
                name="detect_primary_object_1d_denoising_1c_40",
                input_types=["grid"],
                output_type="object",
                description="Detect primary object.",
            )
        )
        plan.add_nl_function(
            NLFunction(
                name="compact",
                input_types=["object", "int"],
                output_type="object",
                description="Compact detected object to index 2.",
                arg_values=OrderedDict([("start_index", 2)]),
            )
        )
        plan.add_nl_function(
            NLFunction(
                name="to_grid",
                input_types=["object", "int"],
                output_type="grid",
                description="Render object to grid.",
                arg_values=OrderedDict([("length", 10)]),
            )
        )
        executor = Executor(library)

        for input_colors, output_colors in dataset.get_training_data():
            predicted = executor.execute(plan, Grid1D(input_colors))
            self.assertEqual(predicted.to_colors(), output_colors)

        test_grid = Grid1D(dataset.get_test_inputs()[0])
        prediction = executor.execute(plan, test_grid)
        self.assertEqual(prediction.to_colors(), [0, 0, 7, 7, 7, 0, 0, 0, 0, 0])


class ExecutorLLMTest(unittest.TestCase):
    def test_executor_llm_path(self) -> None:
        library = FunctionLibrary()
        plan = Plan()
        plan.add_nl_function(
            NLFunction(
                name="paint_all_twos",
                input_types=["grid"],
                output_type="grid",
                description="Replace every cell with colour 2 regardless of input.",
            )
        )
        stub = StubLLMClient(['{"type": "grid", "colors": [2, 2, 2]}'])
        executor = Executor(library, openai_client=stub, model_name="stub-model")
        result = executor.execute(plan, Grid1D([0, 1, 0]))
        self.assertEqual(result.to_colors(), [2, 2, 2])

    def test_executor_retries_output_type_error(self) -> None:
        library = FunctionLibrary()
        plan = Plan()
        plan.add_nl_function(
            NLFunction(
                name="llm_grid",
                input_types=["grid"],
                output_type="grid",
                description="Produce a grid filled with 5s.",
            )
        )
        stub = StubLLMClient(
            [
                '{"type": "object", "indices": [0], "color": 3}',
                '{"type": "grid", "colors": [5, 5, 5]}',
            ]
        )
        executor = Executor(library, openai_client=stub, model_name="stub-model")
        result = executor.execute(plan, Grid1D([0, 0, 0]))
        self.assertEqual(result.to_colors(), [5, 5, 5])


if __name__ == "__main__":
    unittest.main()
