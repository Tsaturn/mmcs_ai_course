"""Read the course snapshot without modifying practice; export an ODbL catalog.

Run from task 2: python scripts/import_osm.py
Selection and normalization use the course's rows_from function, read via runpy.
The generated catalog is self-contained at runtime.
"""
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRACTICE = ROOT.parent / "week2" / "practice"
KINDS = {"cafe":"Кафе", "restaurant":"Ресторан", "fast_food":"Быстрое питание",
         "bar":"Бар", "pub":"Паб", "ice_cream":"Мороженое", "bakery":"Пекарня",
         "pharmacy":"Аптека", "supermarket":"Супермаркет", "convenience":"Продукты",
         "coffee_shop":"Кофейный магазин", "hotel":"Отель", "museum":"Музей",
         "park":"Парк", "bank":"Банк", "parcel_locker":"Постамат", "post_office":"Почта"}
CUISINES = {"russian":"Русская", "italian":"Итальянская", "japanese":"Японская",
            "chinese":"Китайская", "georgian":"Грузинская", "pizza":"Пицца",
            "coffee_shop":"Кофе", "burger":"Бургеры", "regional":"Региональная",
            "dumpling":"Пельмени", "dumplings":"Пельмени", "asian":"Азиатская",
            "sushi":"Суши", "kebab":"Кебаб", "sandwich":"Сэндвичи"}

def build():
    raw = json.loads((PRACTICE / "data/rostov_poi.json").read_text(encoding="utf-8"))
    module = runpy.run_path(str(PRACTICE / "make_poi_dataset.py"))
    rows = module["rows_from"](raw)
    # rows_from preserves selection order. Recover original OSM IDs, not generated IDs.
    selected = []
    for element in raw["elements"]:
        if module["rows_from"]({"elements":[element]}):
            selected.append(element)
    names = ["id","osm_type","category","kind","name","brand","street","housenumber",
             "hours","is_24_7","cuisine","internet","wheelchair","outdoor_seating",
             "takeaway","phone","website","lat","lon"]
    places = []
    for row, original in zip(rows, selected, strict=True):
        p = dict(zip(names,row,strict=True))
        tags = original["tags"]
        p["id"] = f"osm-{original['type']}-{original['id']}"
        p["source_url"] = f"https://www.openstreetmap.org/{original['type']}/{original['id']}"
        p["name"] = p["name"] or p["brand"] or KINDS.get(p["kind"],p["kind"])+" (без названия)"
        p["kind_label"] = KINDS.get(p["kind"],p["kind"])
        p["cuisine_raw"] = p["cuisine"]
        p["cuisine"] = ", ".join(CUISINES.get(c,c) for c in (p["cuisine"] or "").split(";") if c) or p["kind_label"]
        p["street"] = " ".join(str(v) for v in (p["street"],p["housenumber"]) if v) or "Адрес в снимке не указан"
        p["features"] = [label for key,label in (("internet","Wi-Fi"),("wheelchair","Доступно для колясок"),
                         ("outdoor_seating","Места на улице"),("takeaway","Еда навынос")) if p[key]==1]
        p["description"] = ". ".join(v for v in (p["kind_label"],p["cuisine"],tags.get("description"),
                                    tags.get("description:ru"),", ".join(p["features"])) if v)
        p.update(price=None,rating=None,menu=[],emoji="📍",color="sage")
        places.append(p)
    target = ROOT / "data/places.json"
    target.write_text(json.dumps(places,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Imported {len(places)} OSM places; raw elements: {len(raw['elements'])}")

if __name__ == "__main__":
    build()
