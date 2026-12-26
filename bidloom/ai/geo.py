"""Heuristic country detection (approximate, never presented as a verified fact)."""

from __future__ import annotations

import re

# Country aliases (RU/EN). Short ambiguous codes like "US" are intentionally avoided.
_COUNTRY_ALIASES: dict[str, list[str]] = {
    "RU": ["россия", "россии", "россию", "рф", "russia", "russian federation", "москва", "москве", "москвы", "москву", "санкт-петербург", "петербург", "спб"],
    "UA": ["украина", "украине", "украину", "україна", "україні", "ukraine", "киев", "киеве", "київ", "харьков", "харьків", "одесса", "одеса", "львов", "львів", "днепр", "дніпро"],
    "KZ": ["казахстан", "казахстане", "kazakhstan", "алматы", "алма-ата", "астана"],
    "BY": ["беларусь", "белоруссия", "belarus", "минск"],
    "GE": ["грузия", "georgia", "тбилиси"],
    "AM": ["армения", "armenia", "ереван"],
    "AZ": ["азербайджан", "azerbaijan", "баку"],
    "UZ": ["узбекистан", "uzbekistan", "ташкент"],
    "KG": ["кыргызстан", "киргизия", "kyrgyzstan"],
    "MD": ["молдова", "молдавия", "moldova", "кишинев", "кишинёв"],
    "PL": ["польша", "польше", "poland", "варшава", "warsaw", "краков", "krakow"],
    "DE": ["германия", "германии", "germany", "berlin", "берлин", "мюнхен", "munich"],
    "US": ["сша", "соединенные штаты", "соединённые штаты", "usa", "united states", "u.s.", "new york", "san francisco", "california", "texas", "seattle", "boston", "austin"],
    "GB": ["великобритания", "англия", "uk", "united kingdom", "britain", "london", "лондон", "манчестер"],
    "CA": ["канада", "canada", "toronto", "vancouver", "montreal"],
    "AU": ["австралия", "australia", "sydney", "melbourne"],
    "IN": ["индия", "india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune"],
    "PK": ["пакистан", "pakistan", "karachi", "lahore", "islamabad"],
    "IL": ["израиль", "israel", "tel aviv", "bat yam", "иерусалим"],
    "TR": ["турция", "turkey", "türkiye", "istanbul", "анкара"],
    "AE": ["оаэ", "uae", "united arab emirates", "dubai", "дубай", "abu dhabi"],
    "ES": ["испания", "spain", "madrid", "barcelona"],
    "IT": ["италия", "italy", "rome", "milan"],
    "FR": ["франция", "france", "paris", "париж"],
    "NL": ["нидерланды", "netherlands", "amsterdam"],
    "SE": ["швеция", "sweden", "stockholm"],
    "CH": ["швейцария", "switzerland", "zurich", "geneva"],
    "CY": ["кипр", "cyprus", "limassol", "nicosia"],
    "RS": ["сербия", "serbia", "belgrade"],
    "ME": ["черногория", "montenegro"],
    "LV": ["латвия", "latvia", "riga"],
    "LT": ["литва", "lithuania", "vilnius"],
    "EE": ["эстония", "estonia", "tallinn"],
    "FI": ["финляндия", "finland", "helsinki"],
    "CZ": ["чехия", "czechia", "czech republic", "prague", "прага"],
    "RO": ["румыния", "romania", "bucharest"],
    "BG": ["болгария", "bulgaria", "sofia"],
    "HU": ["венгрия", "hungary", "budapest"],
    "PT": ["португалия", "portugal", "lisbon"],
    "AT": ["австрия", "austria", "vienna"],
    "BE": ["бельгия", "belgium", "brussels"],
    "DK": ["дания", "denmark", "copenhagen"],
    "NO": ["норвегия", "norway", "oslo"],
    "IE": ["ирландия", "ireland", "dublin"],
    "JP": ["япония", "japan", "tokyo", "тосима", "токио"],
    "KR": ["южная корея", "корея", "south korea", "seoul", "сеул"],
    "SG": ["сингапур", "singapore"],
    "BR": ["бразилия", "brazil", "são paulo", "sao paulo"],
    "MX": ["мексика", "mexico"],
    "AR": ["аргентина", "argentina", "buenos aires"],
    "ZA": ["юар", "south africa"],
    "NG": ["нигерия", "nigeria", "lagos"],
    "EG": ["египет", "egypt", "cairo"],
    "SA": ["саудовская аравия", "saudi arabia", "riyadh"],
    "VN": ["вьетнам", "vietnam"],
    "TH": ["таиланд", "thailand", "bangkok"],
    "ID": ["индонезия", "indonesia", "jakarta"],
    "PH": ["филиппины", "philippines", "manila"],
    "MY": ["малайзия", "malaysia", "kuala lumpur"],
    "CN": ["китай", "china", "beijing", "shanghai", "гуанчжоу", "фошань"],
    "HK": ["гонконг", "hong kong"],
    "TW": ["тайвань", "taiwan", "taipei"],
    "NZ": ["новая зеландия", "new zealand", "auckland"],
    "CL": ["чили", "chile", "santiago"],
}

# Avoid matching common words/abbreviations inside other words.
_ALIAS_PATTERNS: list[tuple[str, re.Pattern[str]]] = []
for _code, _aliases in _COUNTRY_ALIASES.items():
    for _alias in sorted(set(_aliases), key=len, reverse=True):
        _ALIAS_PATTERNS.append((_code, re.compile(r"(?<![\w])" + re.escape(_alias) + r"(?![\w])", re.IGNORECASE)))

_LOCATION_LINE_RE = re.compile(r"(?im)^\s*(?:location|локация|местоположение|город)\s*:\s*([^\n|]{2,100})")
_BASED_IN_RE = re.compile(r"(?i)\b(?:based\s+in|located\s+in|live\s+in|living\s+in|located\s+at|базируется\s+в|нахожусь\s+в|живу\s+в|из\s+города)\s+([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\s\-]{1,45})")


def _match_codes(text: str) -> list[str]:
    codes: list[str] = []
    for code, pattern in _ALIAS_PATTERNS:
        if pattern.search(text) and code not in codes:
            codes.append(code)
    return codes


def detect_country(text: str, *, source: str | None = None, community: str | None = None) -> str | None:
    """Return an ISO country code when the author's location is reasonably clear.

    Priority: explicit "Location: ..." / "based in ..." line, then a single
    unambiguous country mention. Multiple different countries -> None (unknown),
    because mentioning a country does not prove where the author is.
    """
    if not text:
        return None
    for regex in (_LOCATION_LINE_RE, _BASED_IN_RE):
        for match in regex.finditer(text):
            snippet = match.group(1)
            # Location lines often contain "City, Country" or "City, ST (remote)".
            codes = _match_codes(snippet)
            if codes:
                return codes[0]
            if regex is _BASED_IN_RE:
                codes = _match_codes(match.group(0))
                if codes:
                    return codes[0]
    # Mentions of client markets ("клиенты из США", "customers in Germany") say
    # nothing reliable about the author's own location — ignore such clauses.
    cleaned = re.sub(
        r"[^.\n]*(?:клиент\w*|заказчик\w*|рын\w*|аудитор\w*|пользовател\w*|customers?|clients?|market|audience|users?)[^.\n]*",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    all_codes = _match_codes(cleaned)
    if len(all_codes) == 1:
        return all_codes[0]
    return None
