"""Generate a full curriculum (>= 60 items) from the seed schema.

Keeps the 12 hand-written seed items and adds procedurally generated items
across 5 sub-skills: counting, number_sense, addition, subtraction, word_problem.

Output: data/T3.1_Math_Tutor/curriculum_full.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT / "data" / "T3.1_Math_Tutor" / "curriculum_seed.json"
OUT = ROOT / "data" / "T3.1_Math_Tutor" / "curriculum_full.json"

KIN_NUM = {
    0: "zeru", 1: "rimwe", 2: "kabiri", 3: "gatatu", 4: "kane", 5: "gatanu",
    6: "gatandatu", 7: "karindwi", 8: "umunani", 9: "icyenda", 10: "icumi",
}
FR_NUM = {
    0: "zero", 1: "un", 2: "deux", 3: "trois", 4: "quatre", 5: "cinq",
    6: "six", 7: "sept", 8: "huit", 9: "neuf", 10: "dix",
}

LOCAL_OBJECTS = [
    ("goats",      "ihene",       "chèvres"),
    ("mangoes",    "imyembe",     "mangues"),
    ("tomatoes",   "inyanya",     "tomates"),
    ("beans",      "ibishyimbo",  "haricots"),
    ("drums",      "ingoma",      "tambours"),
    ("cows",       "inka",        "vaches"),
    ("books",      "ibitabo",     "livres"),
    ("pencils",    "amakaramu",   "crayons"),
    ("bananas",    "amatoke",     "bananes"),
    ("cookies",    "amabiskwi",   "biscuits"),
]


def age_band(difficulty: int) -> str:
    if difficulty <= 2:
        return "5-6"
    if difficulty <= 5:
        return "6-7"
    if difficulty <= 7:
        return "7-8"
    return "8-9"


def mk_item(item_id, skill, difficulty, stem_en, stem_fr, stem_kin, answer_int, visual):
    """Every item must ship ``stem_en``, ``stem_fr``, and ``stem_kin`` so the
    demo language switch never silently falls back to English."""
    return {
        "id": item_id,
        "skill": skill,
        "difficulty": difficulty,
        "age_band": age_band(difficulty),
        "stem_en": stem_en,
        "stem_fr": stem_fr,
        "stem_kin": stem_kin,
        "answer_int": answer_int,
        "visual": visual,
    }


def counting_items(rng, n=15, start=100):
    items = []
    for i in range(n):
        count = rng.randint(2, 10)
        en, kin, fr = rng.choice(LOCAL_OBJECTS)
        diff = 1 if count <= 4 else (2 if count <= 7 else 3)
        items.append(mk_item(
            f"C{start + i:03d}", "counting", diff,
            f"How many {en}?",
            f"Combien de {fr}?",
            f"{kin.capitalize()} zingahe?",
            count, f"{en}_{count}",
        ))
    return items


def number_sense_items(rng, n=12, start=100):
    items = []
    for i in range(n):
        mode = rng.choice(["compare", "between", "next"])
        if mode == "compare":
            a, b = rng.sample(range(1, 20), 2)
            ans = max(a, b)
            items.append(mk_item(
                f"N{start + i:03d}", "number_sense", 3 if max(a, b) < 10 else 5,
                f"Which number is bigger: {a} or {b}?",
                f"Quel nombre est plus grand : {a} ou {b} ?",
                f"Ni iyihe nimero nini: {a} cyangwa {b}?",
                ans, f"compare_{a}_{b}",
            ))
        elif mode == "between":
            x = rng.randint(10, 90)
            items.append(mk_item(
                f"N{start + i:03d}", "number_sense", 7,
                f"What number comes between {x} and {x + 2}?",
                f"Quel nombre se trouve entre {x} et {x + 2} ?",
                f"Ni iyihe nimero iri hagati ya {x} na {x + 2}?",
                x + 1, f"between_{x}_{x+2}",
            ))
        else:
            x = rng.randint(1, 19)
            items.append(mk_item(
                f"N{start + i:03d}", "number_sense", 2 if x < 10 else 4,
                f"What number comes right after {x}?",
                f"Quel nombre vient juste après {x} ?",
                f"Ni iyihe nimero ikurikira {x}?",
                x + 1, f"next_{x}",
            ))
    return items


def addition_items(rng, n=15, start=100):
    items = []
    for i in range(n):
        if i < 6:
            a, b = rng.randint(1, 5), rng.randint(1, 5)
            diff = 2
        elif i < 12:
            a, b = rng.randint(1, 10), rng.randint(1, 10)
            diff = 4
        else:
            a, b = rng.randint(10, 40), rng.randint(5, 30)
            diff = 8
        items.append(mk_item(
            f"A{start + i:03d}", "addition", diff,
            f"{a} plus {b} equals?",
            f"{a} plus {b}, ça fait combien ?",
            f"{a} na {b} byose ni angahe?",
            a + b, f"add_{a}_{b}",
        ))
    return items


def subtraction_items(rng, n=12, start=100):
    items = []
    for i in range(n):
        if i < 5:
            a = rng.randint(3, 9); b = rng.randint(1, a - 1)
            diff = 3
        elif i < 9:
            a = rng.randint(10, 20); b = rng.randint(1, a - 1)
            diff = 5
        else:
            a = rng.randint(30, 90); b = rng.randint(10, a - 5)
            diff = 9
        items.append(mk_item(
            f"S{start + i:03d}", "subtraction", diff,
            f"{a} minus {b} equals?",
            f"{a} moins {b}, ça fait combien ?",
            f"{a} kuraho {b} bisigara angahe?",
            a - b, f"sub_{a}_{b}",
        ))
    return items


# Singular + RWF opener phrases per English plural noun (for money word problems)
_OBJ_FOR_RWF = {
    "tomatoes": ("tomate", "Inyanya", "Inyanya imwe igura"),
    "goats": ("chèvre", "Ihene", "Ihene imwe igura"),
    "mangoes": ("mangue", "Imyembe", "Imyembe imwe igura"),
    "beans": ("haricot", "Ibishyimbo", "Ikibindi cy'ibishyimbo — buri kimwe kigura"),
    "drums": ("tambour", "Ingoma", "Ingoma imwe igura"),
    "cows": ("vache", "Inka", "Inka imwe igura"),
    "books": ("livre", "Ibitabo", "Igitabo kimwe kigura"),
    "pencils": ("crayon", "Amakaramu", "Akaramu kamwe kagura"),
    "bananas": ("banane", "Amatoke", "Matoke imwe igura"),
    "cookies": ("biscuit", "Amabiskwi", "Kuki imwe igura"),
}


def word_problem_items(rng, n=10, start=100):
    items = []
    templates = [
        {
            "op": "add",
            "en": "Mama has {a} {obj} and buys {b} more. How many now?",
            "fr": "Maman a {a} {obj_fr} et en achète {b} de plus. Combien au total ?",
            "kin": "Mama afite {a} {obj_kin} kandi agura indi {b}. Ubu zingahe?",
        },
        {
            "op": "sub",
            "en": "{name} has {a} {obj}. She gives away {b}. How many remain?",
            "fr": "{name} a {a} {obj_fr}. Elle en donne {b}. Combien reste-t-il ?",
            "kin": "{name} afite {a} {obj_kin}. Atanga {b}. Hasigaye angahe?",
        },
        {
            "op": "div3",
            "en": "Three children share {a} {obj} equally. How many does each get?",
            "fr": "Trois enfants partagent {a} {obj_fr} équitablement. Combien chacun reçoit-il ?",
            "kin": "Abana batatu bagabana {a} {obj_kin} ku buryo burungana. Umwe abona angahe?",
        },
        {
            "op": "rwf",
            "en": "A {obj_sing} costs {p} RWF. Mama has {m} RWF. How many {obj} can she buy?",
            "fr": "Un {obj_fr_sing} coûte {p} RWF. Maman a {m} RWF. Combien de {obj_fr} peut-elle acheter ?",
            "kin": "{kin_rwf_opener} RWF {p}. Mama afite RWF {m}. Ashobora kugura {obj_kin} zingahe?",
        },
    ]
    names = ["Sara", "Keza", "Aline", "Eric", "Jean", "Mugabo"]
    for i in range(n):
        tpl = rng.choice(templates)
        op = tpl["op"]
        en, kin_obj, fr_obj = rng.choice(LOCAL_OBJECTS)
        obj = en
        obj_fr = fr_obj
        obj_kin = kin_obj.lower()
        obj_sing = en.rstrip("s") or en
        name = rng.choice(names)
        if op == "add":
            a, b = rng.randint(3, 12), rng.randint(2, 9)
            ans = a + b
            diff = 5
            stem_en = tpl["en"].format(a=a, b=b, obj=obj)
            stem_fr = tpl["fr"].format(a=a, b=b, obj_fr=obj_fr)
            stem_kin = tpl["kin"].format(a=a, b=b, obj_kin=obj_kin)
        elif op == "sub":
            a = rng.randint(5, 15)
            b = rng.randint(1, a - 1)
            ans = a - b
            diff = 6
            stem_en = tpl["en"].format(name=name, a=a, b=b, obj=obj)
            stem_fr = tpl["fr"].format(name=name, a=a, b=b, obj_fr=obj_fr)
            stem_kin = tpl["kin"].format(name=name, a=a, b=b, obj_kin=obj_kin)
        elif op == "div3":
            ans = rng.randint(2, 6)
            a = ans * 3
            diff = 7
            stem_en = tpl["en"].format(a=a, obj=obj)
            stem_fr = tpl["fr"].format(a=a, obj_fr=obj_fr)
            stem_kin = tpl["kin"].format(a=a, obj_kin=obj_kin)
        else:
            p = rng.choice([50, 100, 150, 200])
            ans = rng.randint(3, 9)
            m = p * ans + rng.choice([0, 25, 50])
            diff = 8
            obj_fr_sing, _, kin_rwf_opener = _OBJ_FOR_RWF.get(
                obj, ("chose", "ibintu", "Ikintu kimwe kigura"),
            )
            stem_en = tpl["en"].format(p=p, m=m, obj=obj, obj_sing=obj_sing)
            stem_fr = tpl["fr"].format(
                p=p, m=m, obj_fr=obj_fr, obj_fr_sing=obj_fr_sing,
            )
            stem_kin = tpl["kin"].format(
                p=p, m=m, obj_kin=obj_kin, kin_rwf_opener=kin_rwf_opener,
            )
        items.append(mk_item(
            f"W{start + i:03d}", "word_problem", diff,
            stem_en, stem_fr, stem_kin, ans, f"wp_{op}_{i}",
        ))
    return items


def main():
    rng = random.Random(42)
    with open(SEED, encoding="utf-8") as f:
        seed = json.load(f)
    items = list(seed)
    items += counting_items(rng)
    items += number_sense_items(rng)
    items += addition_items(rng)
    items += subtraction_items(rng)
    items += word_problem_items(rng)
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    by_skill = {}
    for it in items:
        by_skill[it["skill"]] = by_skill.get(it["skill"], 0) + 1
    print(f"Wrote {len(items)} items to {OUT}")
    print("By skill:", by_skill)


if __name__ == "__main__":
    main()
