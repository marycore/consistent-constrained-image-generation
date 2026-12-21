"""Soft-TIFA questions asked about every COCO image, whatever its constraint.

Unlike CLEVR, there are no "only these shapes" or "only these colors" questions: a realistic photo
naturally contains other things and colors, such as a gray road.
"""
from __future__ import annotations


def generic_questions(sat: bool, number_of_objects: int) -> dict[str, str]:
    subqa: dict[str, str] = {}
    if sat:
        subqa['Is the image an empty scene with white background?'] = 'no'
        subqa['How many objects are in the scene?'] = 'n ='+str(number_of_objects)
    else:
        subqa['Is the image an empty scene with white background?'] = 'yes'
        subqa['State True or False: There is some object in the image.'] = 'False'
        subqa['How many objects are in the scene?'] = 'n ='+str(0)
    return subqa
