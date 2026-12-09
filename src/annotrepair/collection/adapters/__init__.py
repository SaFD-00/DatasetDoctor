from importlib import import_module

NAMES = ("coco", "open_images", "taco", "pet", "kitti", "visdrone", "dfg", "gwhd", "deepfruits", "wgisd", "fruits", "rdd")


def create(name, context):
    if name not in NAMES:
        raise ValueError(f"지원하지 않는 데이터셋: {name}")
    return import_module(f"{__name__}.{name}").Dataset(context)


from .splits import expand_splits
