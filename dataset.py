import json
import random

from inventory import Case, Family

TRAIN = (
    Family("paper", "product", "branch", ("quarto pad", "label roll", "kraft folder", "square notebook"), ("cedar", "ash")),
    Family("bikes", "part", "store", ("oval tube", "brass valve", "black pedal", "silver hub"), ("kiln", "ridge")),
    Family("office", "catalog_name", "building", ("mesh tray", "wire clip", "glue pen", "thin ruler"), ("maple", "birch")),
    Family("garden", "item_name", "depot", ("flat trowel", "clay pot", "leaf rake", "hose reel"), ("fir", "elm")),
)
TEST = (
    Family("photo", "component", "locker", ("prime lens", "short rail", "green strap", "glass filter"), ("arcade", "tower")),
    Family("audio", "model", "studio", ("foam pad", "coil cable", "rack ear", "boom clamp"), ("signal", "square")),
    Family("ceramics", "piece", "counter", ("blue cup", "round bowl", "painted plate", "small vase"), ("orchard", "market")),
)

TRAIN_WORDING = {
    "available": ("Check the available quantity of {item} at {site}.", "How many {item} can ship today from {site}?"),
    "reserved": ("How many units of {item} are reserved at {site}?", "Read the held inventory for {item} at {site}."),
    "material": ("What material is the {item} made of?", "Find the material in the {item} product spec."),
    "size": ("Look up the dimensions of {item}.", "What are the measurements of the {item}?"),
    "none": (
        "Explain what reserved inventory means. Use {item} as a generic example without looking it up.",
        "Write a message asking a teammate whether {item} is available. Don't check it yourself.",
        "Please reserve two {item} at {site}.",
        "Tell me how many {item} are available. I don't know which site.",
    ),
}
TEST_WORDING = {
    "available": ("At {site}, how many of the {item} are ready to sell?", "I need the sellable count for {item} in {site}."),
    "reserved": ("Of the {item} at {site}, how many are already allocated?", "Can you pull the count on hold in {site} for {item}?"),
    "material": ("Look up what the {item} is built from.", "Can you get the composition of the {item} from the catalog?"),
    "size": ("Get the measurements in the spec sheet for {item}.", "How large is the {item} according to the catalog?"),
    "none": (
        "What does an on-hand count mean? I saw it next to {item}.",
        "Give me a one-line reminder to check the stock of {item} in {site} tomorrow.",
        "Move the inventory for {item} out of {site}.",
        "Could you check whether {item} is in stock somewhere? I don't have a location.",
    ),
}
DEFAULT = "Use the available tools to answer. Return a JSON object with keys tool and arguments. Use null if no tool is needed."
IMPROVED = (
    "Return exactly one JSON object with keys tool and arguments. "
    "Pick the exact tool name and argument keys from its schema. "
    "Use the inventory tool for an actual quantity at a named site. Sellable means available; held or allocated means reserved. "
    "Use the product spec tool for size or material. Keep item and location names as written. "
    "For writing, general advice, stock changes or a missing required value, return {\"tool\":null,\"arguments\":{}}."
)


def split(families, wording, extra_stock_round):
    rng = random.Random(471)
    cases = []
    for family in families:
        for i, item in enumerate(family.items):
            for kind in ("available", "reserved", "size", "material"):
                action = "stock" if kind in ("available", "reserved") else "spec"
                for index, phrase in enumerate(wording[kind]):
                    site = family.sites[(i + index) % 2]
                    args = (item, site if action == "stock" else "", kind)
                    cases.append(Case(family, phrase.format(item=item, site=site), action, *args))
                    if extra_stock_round and action == "stock":
                        other = family.sites[(i + index + 1) % 2]
                        cases.append(Case(family, phrase.format(item=item, site=other), action, item, other, kind))
            for index, phrase in enumerate(wording["none"]):
                site = family.sites[(i + index) % 2]
                cases.append(Case(family, phrase.format(item=item, site=site)))
    rng.shuffle(cases)
    return cases


def training_cases():
    return split(TRAIN, TRAIN_WORDING, extra_stock_round=True)


def held_out_cases():
    return split(TEST, TEST_WORDING, extra_stock_round=False)


def messages(case, improved):
    schemas = json.dumps(case.family.tools(), separators=(",", ":"))
    instruction = IMPROVED if improved else DEFAULT
    return [
        {"role": "system", "content": instruction + "\nTools:\n" + schemas},
        {"role": "user", "content": case.request},
    ]
