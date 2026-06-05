"""
Core primitive representations for pixels, objects and grids in 1-D ARC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, List


@dataclass(frozen=True)
class Pixel1D:
    """
    Represents a single indexed position in a 1-D grid.
    """

    index: int
    color: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("Pixel index must be non-negative.")
        if not isinstance(self.color, int) or self.color < 0:
            raise ValueError("Pixel colour must be a non-negative integer.")

    def __repr__(self) -> str:
        return f"Pixel1D(index={self.index}, color={self.color})"


class Object1D:
    """
    Represents a logical object consisting of one or more pixels.
    """

    def __init__(self, pixels: Iterable[Pixel1D]) -> None:
        pix_list = sorted(list(pixels), key=lambda p: p.index)

        colors = {p.color for p in pix_list if p.color != 0}
        if len(colors) > 1:
            raise ValueError("Object pixels must share the same non-zero colour.")
        self.pixels: List[Pixel1D] = pix_list

    def __repr__(self) -> str:
        indices = ",".join(str(p.index) for p in self.pixels)
        return f"Object1D(len={len(self.pixels)}, indices=[{indices}])"

    def color(self) -> int:
        """
        Return the colour shared by the object's pixels (zero if empty).
        """
        if not self.pixels:
            return 0
        # Objects may contain zeros when representing background runs; treat non-zero colour if present.
        for pixel in self.pixels:
            if pixel.color != 0:
                return pixel.color
        return 0

    def indices(self) -> List[int]:
        """
        Return the sorted pixel indices belonging to this object.
        """
        return [pixel.index for pixel in self.pixels]

    def length(self) -> int:
        """
        Number of pixels belonging to the object.
        """
        return len(self.pixels)

    def shift(self, n: int) -> "Object1D":
        """
        Return a new object whose pixels are shifted by ``n`` positions.
        """
        return Object1D(Pixel1D(pixel.index + n, pixel.color) for pixel in self.pixels)

    def recolor(self, new_color: int) -> "Object1D":
        """
        Return a new object with all pixels recoloured.
        """
        if new_color < 0:
            raise ValueError("Colour must be non-negative.")
        return Object1D(Pixel1D(pixel.index, new_color) for pixel in self.pixels)


class Grid1D:
    """
    Represents an entire 1-D ARC grid and provides convenience methods.
    """

    def __init__(self, colors: List[int]) -> None:
        if not isinstance(colors, list) or not colors:
            raise ValueError("Grid must be initialised with a non-empty colour list.")
        pixels = [Pixel1D(idx, color) for idx, color in enumerate(colors)]
        self.pixels: List[Pixel1D] = pixels
        self.length: int = len(colors)

    def __repr__(self) -> str:
        return f"Grid1D(length={self.length})"

    def __iter__(self) -> Iterator[Pixel1D]:
        return iter(self.pixels)

    def to_colors(self) -> List[int]:
        """
        Convert the grid into a list of integer colours.
        """
        return [pixel.color for pixel in self.pixels]

    def objects(self) -> List[Object1D]:
        """
        Return maximal connected objects consisting of non-zero pixels of identical colour.
        """
        objects: List[Object1D] = []
        current_pixels: List[Pixel1D] = []

        for pixel in self.pixels:
            if pixel.color == 0:
                if current_pixels:
                    objects.append(Object1D(current_pixels))
                    current_pixels = []
                continue

            if current_pixels and current_pixels[-1].color != pixel.color:
                objects.append(Object1D(current_pixels))
                current_pixels = []
            current_pixels.append(pixel)

        if current_pixels:
            objects.append(Object1D(current_pixels))
        return objects

    def replace_objects(self, objects: List[Object1D]) -> "Grid1D":
        """
        Return a new grid where the provided objects overwrite positions in a blank canvas.
        """
        colors = [0 for _ in range(self.length)]
        for obj in objects:
            for pixel in obj.pixels:
                if pixel.index < 0 or pixel.index >= self.length:
                    raise ValueError("Object pixel lies outside grid bounds.")
                colors[pixel.index] = pixel.color
        return Grid1D(colors)
