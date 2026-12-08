"""PlantVillage sinflari uchun o'zbekcha nomlar va umumiy agrotexnik tavsiyalar.

Tavsiyalar umumiy xarakterga ega; kimyoviy vosita va uning me'yori har doim
mahalliy agronom yoki o'simliklarni himoya qilish xizmati bilan kelishiladi.
"""

_FUNGAL = ("Kasallangan barglarni yig'ib olib, daladan chiqarib yo'q qiling. Barglarni ho'llamaydigan "
           "(tomchilatib yoki egat orqali) sug'orishni qo'llang, o'simliklar orasida havo aylanishini ta'minlang. "
           "Fungitsid tanlash va me'yori bo'yicha agronom bilan maslahatlashing.")
_BACT = ("Kasallangan o'simlik qismlarini olib tashlang, ustidan sug'orishdan saqlaning, ish qurollarini "
         "dezinfeksiya qiling. Sog'lom, sertifikatlangan urug' va ko'chatdan foydalaning. Mis saqlovchi preparatlar "
         "bo'yicha agronom tavsiyasini oling.")
_VIRUS = ("Virusli kasallik davolanmaydi: kasallangan o'simliklarni ildizi bilan sug'urib, yo'q qiling. "
          "Virusni tarqatuvchi hasharotlarga (oqqanot, shira) qarshi kurashing va chidamli navlarni tanlang.")
_HEALTHY = "Barg sog'lom ko'rinadi. Dalani muntazam kuzatishni davom ettiring."

INFO = {
    "Apple___Apple_scab": ("Olma: parsha (Venturia inaequalis)", _FUNGAL + " Kuzda to'kilgan barglarni yo'qotish keyingi yil yuqishini kamaytiradi."),
    "Apple___Black_rot": ("Olma: qora chirish", _FUNGAL + " Qurigan shoxlar va mumiyolangan mevalarni kesib tashlang."),
    "Apple___Cedar_apple_rust": ("Olma: zang kasalligi", _FUNGAL + " Yaqin atrofdagi archa (oraliq xo'jayin) bilan masofani hisobga oling."),
    "Apple___healthy": ("Olma: sog'lom", _HEALTHY),
    "Blueberry___healthy": ("Ko'k meva (golubika): sog'lom", _HEALTHY),
    "Cherry_(including_sour)___Powdery_mildew": ("Gilos/olcha: un-shudring", _FUNGAL),
    "Cherry_(including_sour)___healthy": ("Gilos/olcha: sog'lom", _HEALTHY),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": ("Makkajo'xori: kulrang dog'lanish (serkosporoz)", _FUNGAL + " Almashlab ekishni qo'llang."),
    "Corn_(maize)___Common_rust_": ("Makkajo'xori: oddiy zang", _FUNGAL + " Chidamli duragaylarni tanlang."),
    "Corn_(maize)___Northern_Leaf_Blight": ("Makkajo'xori: shimoliy barg kuyishi (gelmintosporioz)", _FUNGAL + " O'simlik qoldiqlarini chuqur haydab ko'mib tashlang."),
    "Corn_(maize)___healthy": ("Makkajo'xori: sog'lom", _HEALTHY),
    "Grape___Black_rot": ("Uzum: qora chirish", _FUNGAL + " Mumiyolangan g'ujumlarni tokdan va yerdan yig'ib oling."),
    "Grape___Esca_(Black_Measles)": ("Uzum: eska (qora qizamiq)", "Kasallangan zangni kesib, kesilgan joylarni himoyalang. Kuchli zararlangan tuplarni almashtiring. Agronom bilan maslahatlashing."),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ("Uzum: barg dog'lanishi (izariopsis)", _FUNGAL),
    "Grape___healthy": ("Uzum: sog'lom", _HEALTHY),
    "Orange___Haunglongbing_(Citrus_greening)": ("Apelsin: yashillanish kasalligi (Huanglongbing)", "Davolanmaydi: kasallangan daraxtni olib tashlang, tarqatuvchi psillidga qarshi kurashing va karantin xizmatiga xabar bering."),
    "Peach___Bacterial_spot": ("Shaftoli: bakterial dog'lanish", _BACT),
    "Peach___healthy": ("Shaftoli: sog'lom", _HEALTHY),
    "Pepper,_bell___Bacterial_spot": ("Bulg'or qalampiri: bakterial dog'lanish", _BACT),
    "Pepper,_bell___healthy": ("Bulg'or qalampiri: sog'lom", _HEALTHY),
    "Potato___Early_blight": ("Kartoshka: alternarioz (erta kuyish)", _FUNGAL + " O'simliklarni azot va kaliy bilan muvozanatli oziqlantiring."),
    "Potato___Late_blight": ("Kartoshka: fitoftoroz (kech kuyish)", "Tez tarqaladigan xavfli kasallik! " + _FUNGAL + " Nam havoda ishlovni kechiktirmang."),
    "Potato___healthy": ("Kartoshka: sog'lom", _HEALTHY),
    "Raspberry___healthy": ("Malina: sog'lom", _HEALTHY),
    "Soybean___healthy": ("Soya: sog'lom", _HEALTHY),
    "Squash___Powdery_mildew": ("Qovoqdoshlar: un-shudring", _FUNGAL),
    "Strawberry___Leaf_scorch": ("Qulupnay: barg kuyishi", _FUNGAL),
    "Strawberry___healthy": ("Qulupnay: sog'lom", _HEALTHY),
    "Tomato___Bacterial_spot": ("Pomidor: bakterial dog'lanish", _BACT),
    "Tomato___Early_blight": ("Pomidor: alternarioz (erta kuyish)", _FUNGAL + " Pastki yarusdagi kasal barglarni vaqtida olib tashlang."),
    "Tomato___Late_blight": ("Pomidor: fitoftoroz (kech kuyish)", "Tez tarqaladigan xavfli kasallik! " + _FUNGAL),
    "Tomato___Leaf_Mold": ("Pomidor: kladosporioz (barg mog'ori)", _FUNGAL + " Issiqxonada namlikni pasaytiring va shamollating."),
    "Tomato___Septoria_leaf_spot": ("Pomidor: septorioz (oq dog'lanish)", _FUNGAL),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("Pomidor: o'rgimchakkana", "Bu kasallik emas, zararkunanda. Barg ostini tekshiring, qurg'oqchilikda kana ko'payadi. Akaritsid yoki biologik vosita bo'yicha agronom bilan maslahatlashing."),
    "Tomato___Target_Spot": ("Pomidor: nishonsimon dog'lanish", _FUNGAL),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Pomidor: barg sarg'ayib buralishi virusi", _VIRUS),
    "Tomato___Tomato_mosaic_virus": ("Pomidor: mozaika virusi", _VIRUS + " Qo'l va asboblarni sovun bilan yuving, chekish mahsulotlari bilan aloqadan saqlaning."),
    "Tomato___healthy": ("Pomidor: sog'lom", _HEALTHY),
}


def describe(cls_name):
    return INFO.get(cls_name, (cls_name.replace("___", ": ").replace("_", " "), "Agronom bilan maslahatlashing."))
