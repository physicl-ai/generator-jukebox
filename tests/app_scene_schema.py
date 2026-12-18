"""The parametric app's scene document schema (mini-scenes: File > Import JSON...), as the app checks it with Ajv.

Copied from the app's scene schema (sceneSchema) and physics schema (physicsSchema), 7 Dec 2026. `surface` and `materials` are only typed as objects here: the jukebox
writes neither. When the app's schema changes, copy it again; the test fails on any field the app would refuse."""

VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

PHYSICS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "body": {"enum": ["fixed", "dynamic"]},
        "mass": {"type": "number", "exclusiveMinimum": 0},
        "friction": {"type": "number", "minimum": 0},
        "restitution": {"type": "number", "minimum": 0, "maximum": 1},
    },
}

SCENE = {
    "type": "object",
    "required": ["version", "name", "instances"],
    "additionalProperties": False,
    "properties": {
        "version": {"const": 1},
        "name": {"type": "string", "minLength": 1},
        "instances": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "name", "generator", "params", "position", "rotation", "scale", "visible"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "generator": {"type": "string", "minLength": 1},
                    "generatorVersion": {"type": "string", "pattern": "^[0-9]+[.][0-9]+[.][0-9]+$"},
                    "params": {"type": "object"},
                    "position": VECTOR,
                    "rotation": VECTOR,
                    "scale": {**VECTOR, "items": {"type": "number", "exclusiveMinimum": 0}},
                    "visible": {"type": "boolean"},
                    "surface": {"type": "object"},
                    "materials": {"type": "object"},
                    "physics": PHYSICS,
                    "placementSurface": {"type": "string", "minLength": 1, "maxLength": 240},
                    "hiddenParts": {"type": "array", "maxItems": 5000, "uniqueItems": True,
                                    "items": {"type": "string", "minLength": 1, "maxLength": 4000}},
                    "populationSource": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}
