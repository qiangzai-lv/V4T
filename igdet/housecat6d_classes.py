"""HouseCat6D model names and the append-only Joint246 detector vocabulary."""
from .graspclutter6d_classes import JOINT243_CLASSES

JOINT246_CLASSES = JOINT243_CLASSES + ('teapot', 'drinking glass', 'beverage can')

# Order follows the one-based category IDs in meta.txt.
HOUSE_CATEGORIES = ('box', 'bottle', 'can', 'cup', 'remote', 'teapot',
                    'cutlery', 'glass', 'shoe', 'tube')
HOUSE_TARGETS = ('box', 'bottle', 'food can', 'cup', 'remote control', 'teapot',
                 'cutlery', 'drinking glass', 'shoe', 'squeeze tube')
HOUSE_OVERRIDES = {
    'box-kleenex': 'tissue box',
    'bottle-evian_frozen': 'water bottle',
    'bottle-evian_red': 'water bottle',
    **{'can-' + name: 'beverage can' for name in (
        'beer_delta', 'coke_small', 'fanta', 'hoegaarden', 'monster',
        'monster_blue', 'redbull')},
}
HOUSE_LABELS = frozenset(JOINT246_CLASSES.index(name)
                         for name in (*HOUSE_TARGETS, *HOUSE_OVERRIDES.values()))
HOUSE_SCENES = {
    'train': tuple(f'scene{i:02d}' for i in range(1, 35)),
    'val': ('val_scene1', 'val_scene2'),
    'test': tuple(f'test_scene{i}' for i in range(1, 6)),
}


def house_label(category_id, model):
    if (not 1 <= category_id <= len(HOUSE_CATEGORIES) or
            not model.startswith(HOUSE_CATEGORIES[category_id - 1] + '-')):
        raise ValueError(f'HouseCat6D category mismatch: {category_id} {model}')
    target = HOUSE_OVERRIDES.get(model, HOUSE_TARGETS[category_id - 1])
    return JOINT246_CLASSES.index(target)
