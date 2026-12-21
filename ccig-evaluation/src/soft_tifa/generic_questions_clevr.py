"""Soft-TIFA questions asked about every CLEVR image, whatever its constraint."""
from __future__ import annotations


def generic_questions(sat: bool, number_of_objects: int) -> dict[str, str]:
    subqa: dict[str, str] = {}
    if sat:
        subqa['Is there any shape other than cube, sphere, cylinder?'] = 'no'
        subqa['Are all objects having one of the following colors: gray, red, blue, green, brown, purple, cyan, yellow'] = 'yes'
        subqa['State True or False: All objects are either metal or rubber.'] = 'True'
        subqa['Is the image an empty scene with white background?'] = 'no'
        subqa['How many objects are in the scene?'] = 'n ='+str(number_of_objects)
    else:
        subqa['Is the image an empty scene with white background?'] = 'yes'
        subqa['State True or False: There is some object in the image that is either metal or rubber'] = 'False'
        subqa['State True or False: There is no cube in the image'] = 'True'
        subqa['State True or False: There is a sphere in the image'] = 'False'
        subqa['State True or False: There is a cylinder in the image'] = 'False'
        subqa['How many objects are in the scene?'] = 'n ='+str(0)
    return subqa
