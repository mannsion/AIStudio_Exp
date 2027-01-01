"""Small strict validator for tool schemas, without runtime dependencies."""

import math


def validate(value, schema, path="arguments"):
    expected = schema.get("type")
    types = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "boolean": lambda item: isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item),
    }
    if expected and (expected not in types or not types[expected](value)):
        raise ValueError(f"{path} must be {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']}")
    if expected == "object":
        properties = schema.get("properties", {})
        missing = set(schema.get("required", [])) - value.keys()
        if missing:
            raise ValueError(f"{path} is missing: {', '.join(sorted(missing))}")
        unknown = value.keys() - properties.keys()
        if schema.get("additionalProperties") is False and unknown:
            raise ValueError(f"{path} has unsupported fields: {', '.join(sorted(unknown))}")
        for key, item in value.items():
            if key in properties:
                validate(item, properties[key], f"{path}.{key}")
    elif expected == "array":
        if len(value) < schema.get("minItems", 0):
            raise ValueError(f"{path} has too few items")
        if len(value) > schema.get("maxItems", 10000):
            raise ValueError(f"{path} has too many items")
        for index, item in enumerate(value):
            validate(item, schema.get("items", {}), f"{path}[{index}]")
    elif expected == "string":
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 8192):
            raise ValueError(f"{path} has an invalid length")
    elif expected in {"number", "integer"}:
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            raise ValueError(f"{path} is outside the supported range")
