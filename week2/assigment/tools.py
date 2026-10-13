"""Tool schemas and deterministic demo data. Replace these functions with your own domain."""
from __future__ import annotations
from typing import Any
import math

PLACES = [
    {"name":"Аптека Здоровье","kind":"pharmacy","street":"Большая Садовая","open_24_7":True,"lat":47.222,"lon":39.718},
    {"name":"Аптека Плюс","kind":"pharmacy","street":"Пушкинская","open_24_7":False,"lat":47.225,"lon":39.720},
    {"name":"Кафе Утро","kind":"cafe","street":"Большая Садовая","open_24_7":False,"lat":47.221,"lon":39.719},
    {"name":"Музей города","kind":"museum","street":"Шаумяна","open_24_7":False,"lat":47.224,"lon":39.716},
    {"name":"Парк Горького","kind":"park","street":"Пушкинская","open_24_7":True,"lat":47.223,"lon":39.721},
]
KINDS = {"аптека":"pharmacy", "аптеки":"pharmacy", "pharmacy":"pharmacy",
         "кафе":"cafe", "cafe":"cafe", "музей":"museum", "музеи":"museum",
         "museum":"museum", "парк":"park", "парки":"park", "park":"park"}

SHORT = {
 "find_places": "Search the place database.",
 "count_places": "Count places in the database.",
 "nearest_place": "Find the nearest place to coordinates.",
 "place_details": "Return details for a place ID.",
}
FULL = {
 "find_places": ("Searches city places by category and optional street. Use for questions asking "
                 "which places exist or asking for a list. Do not use to count only or find nearest; "
                 "use count_places or nearest_place. Category may be Russian or English; returns names "
                 "and IDs. Args: kind (category such as pharmacy/cafe/museum/park), street (optional street)."),
 "count_places": ("Counts places of a category in the local city database. Use when the user asks "
                  "how many places exist. Do not use for a list or nearest-place question; use find_places "
                  "or nearest_place. Returns an integer count. Args: kind (category: pharmacy, cafe, museum, park)."),
 "nearest_place": ("Finds the closest place of a category to latitude/longitude. Use only when a coordinate "
                   "pair is given or obtained from another tool. Do not use to list all places or count; "
                   "use find_places or count_places. Coordinates are decimal degrees. Returns nearest name, "
                   "distance in meters, and place ID. Args: lat (latitude), lon (longitude), kind (category)."),
 "place_details": ("Returns hours and phone details for a known place ID. Use after an ID has been returned "
                   "by find_places or nearest_place. Do not guess IDs or use this to search by category. "
                   "Returns opening status and phone. Args: place_id (integer ID from a prior tool result)."),
}
def _kind(value: str) -> str:
    k = KINDS.get(str(value).strip().lower())
    if not k:
        raise ValueError(f"Unsupported kind={value!r}; use pharmacy, cafe, museum, or park")
    return k

def find_places(kind: str, street: str | None = None) -> list[dict[str, Any]]:
    k = _kind(kind)
    rows = [dict(id=i+1, **p) for i,p in enumerate(PLACES) if p["kind"] == k]
    if street:
        rows = [p for p in rows if p["street"].lower() == street.lower()]
    return [{"id":p["id"], "name":p["name"], "street":p["street"]} for p in rows]

def count_places(kind: str) -> int:
    return len(find_places(kind))

def nearest_place(lat: float, lon: float, kind: str) -> dict[str, Any]:
    if isinstance(lat, bool) or isinstance(lon, bool) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Coordinates must be finite decimal degrees: lat [-90,90], lon [-180,180]")
    k = _kind(kind)
    def distance(p):
        a, b = math.radians(lat), math.radians(p["lat"])
        h = math.sin((b-a)/2)**2 + math.cos(a)*math.cos(b)*math.sin(math.radians(p["lon"]-lon)/2)**2
        return 6371000 * 2 * math.asin(math.sqrt(min(1, h)))
    rows = [(distance(p), i+1, p)
            for i,p in enumerate(PLACES) if p["kind"] == k]
    if not rows:
        raise ValueError(f"No places found for kind={kind!r}")
    dist, pid, p = min(rows, key=lambda x:x[0])
    return {"id":pid, "name":p["name"], "distance_m":round(dist), "street":p["street"]}

def place_details(place_id: int) -> dict[str, Any]:
    if type(place_id) is not int:
        raise ValueError("place_id must be an integer")
    if place_id < 1 or place_id > len(PLACES):
        raise ValueError(f"Unknown place_id={place_id}; use an ID returned by a search tool")
    p = PLACES[place_id-1]
    return {"name":p["name"], "open_24_7":p["open_24_7"],
            "phone":f"+7-863-000-{place_id:04d}"}

TOOL_IMPLS = {"find_places":find_places, "count_places":count_places,
              "nearest_place":nearest_place, "place_details":place_details}

def tool_catalog(style: str = "full") -> list[dict[str, Any]]:
    if style not in ("short", "full"):
        raise ValueError("style must be short or full")
    descriptions = FULL if style == "full" else SHORT
    specs = [
      ("find_places", {"kind":{"type":"string","description":"Place category"},
                       "street":{"type":["string","null"],"description":"Optional street name"}},
       ["kind"]),
      ("count_places", {"kind":{"type":"string","description":"Place category"}}, ["kind"]),
      ("nearest_place", {"lat":{"type":"number","description":"Latitude in decimal degrees"},
                         "lon":{"type":"number","description":"Longitude in decimal degrees"},
                         "kind":{"type":"string","description":"Place category"}}, ["lat","lon","kind"]),
      ("place_details", {"place_id":{"type":"integer","description":"ID returned by a prior search"}}, ["place_id"]),
    ]
    examples = {"find_places": '{"kind":"pharmacy","street":"Большая Садовая"}',
                "count_places": '{"kind":"museum"}',
                "nearest_place": '{"lat":47.222,"lon":39.718,"kind":"park"}',
                "place_details": '{"place_id":1}'}
    for name, props, required in specs:
        if "lat" in props:
            props["lat"].update(minimum=-90, maximum=90)
            props["lon"].update(minimum=-180, maximum=180)
        if "place_id" in props:
            props["place_id"]["minimum"] = 1
    return [{"type":"function","function":{"name":name,"description":descriptions[name] +
            (" Example arguments: " + examples[name] if style == "full" else ""),
            "parameters":{"type":"object","properties":props,"required":required,"additionalProperties":False}}}
            for name,props,required in specs]
