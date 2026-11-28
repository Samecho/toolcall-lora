import hashlib
import json
from dataclasses import dataclass

from jsonschema import Draft202012Validator


@dataclass(frozen=True)
class Family:
    prefix: str
    sku_field: str
    location_field: str
    items: tuple[str, ...]
    sites: tuple[str, ...]

    def tool(self, action):
        return {"stock": f"{self.prefix}_levels", "spec": f"{self.prefix}_details"}.get(action)

    def tools(self):
        item = {"type": "string", "description": "Exact item name from the request"}
        stock = {
            self.sku_field: item,
            self.location_field: {"type": "string", "description": "Exact inventory location"},
            "pool": {"enum": ["available", "reserved"], "description": "Inventory bucket"},
        }
        spec = {
            self.sku_field: item,
            "attribute": {"enum": ["size", "material"], "description": "Product fact requested"},
        }
        return {
            self.tool("stock"): tool_definition("Read current inventory quantity by item, site, and bucket", stock),
            self.tool("spec"): tool_definition("Read one product specification by item", spec),
        }


def tool_definition(description, fields):
    return {
        "description": description,
        "parameters": {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False},
    }


@dataclass(frozen=True)
class Case:
    family: Family
    request: str
    action: str = "none"
    item: str = ""
    site: str = ""
    field: str = ""

    def expected(self):
        params = {}
        if self.action != "none":
            params[self.family.sku_field] = self.item
        if self.action == "stock":
            params[self.family.location_field] = self.site
            params["pool"] = self.field
        if self.action == "spec":
            params["attribute"] = self.field
        return {"tool": self.family.tool(self.action), "arguments": params}


def execute(family, call):
    name, args = call["tool"], call["arguments"]
    if name is None:
        if args:
            raise ValueError("no tool cannot accept arguments")
        return None
    schema = family.tools().get(name)
    if schema is None or not Draft202012Validator(schema["parameters"]).is_valid(args):
        raise ValueError("unknown tool or invalid arguments")
    item = args[family.sku_field].strip().casefold()
    if item not in family.items:
        raise ValueError("unknown item")
    if name == family.tool("stock"):
        site = args[family.location_field].strip().casefold()
        if site not in family.sites:
            raise ValueError("unknown site")
        field = args["pool"]
        key = f"{family.prefix}/{site}/{item}/{field}"
        return {"units": int.from_bytes(hashlib.sha256(key.encode()).digest()[:2]) % 137}
    field = args["attribute"]
    key = f"{family.prefix}/{item}/{field}"
    digest = hashlib.sha256(key.encode()).digest()
    if field == "size":
        return {"size_mm": [int(value) + 5 for value in digest[:3]]}
    return {"material": ["aluminum", "steel", "plastic", "wood"][digest[0] % 4]}


def grade(case, output):
    expected = case.expected()
    flags = {
        "json": False,
        "tool": False,
        "arguments": False,
        "execution": False,
        "false_call": False,
    }
    try:
        parsed = json.loads(output)
    except (ValueError, TypeError):
        return flags, "invalid_json"
    if not isinstance(parsed, dict) or set(parsed) != {"tool", "arguments"}:
        return flags, "invalid_envelope"
    name, args = parsed["tool"], parsed["arguments"]
    if (name is not None and not isinstance(name, str)) or not isinstance(args, dict):
        return flags, "invalid_envelope"
    flags["json"] = True
    flags["false_call"] = case.action == "none" and name in case.family.tools()
    if name != expected["tool"]:
        return flags, "false_call" if flags["false_call"] else "wrong_tool"
    flags["tool"] = True
    try:
        actual = execute(case.family, parsed)
    except ValueError:
        return flags, "invalid_arguments"
    flags["arguments"] = {
        key: value.strip().casefold() for key, value in args.items()
    } == expected["arguments"]
    flags["execution"] = actual == execute(case.family, expected)
    if not flags["arguments"]:
        return flags, "wrong_arguments"
    return flags, "ok"
