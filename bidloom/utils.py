"""Shared utility helpers: time, text normalization, language and simhash."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "gclid",
    "fbclid",
    "yclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "ref_url",
    "source",
    "from",
    "spm",
    "_openstat",
}

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_NEWLINES_RE = re.compile(r"\n{3,}")
_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
_WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)


def utcnow() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_iso(value: datetime | None) -> str | None:
    value = ensure_utc(value)
    return value.isoformat() if value else None


def from_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ensure_utc(parsed)


def clean_html(raw: str | None) -> str:
    """Convert a fragment of HTML to readable plain text."""
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|tr)>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "• ", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return normalize_text(text)


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def strip_urls(text: str) -> str:
    return _URL_RE.sub(" ", text)


def truncate(text: str, length: int = 400, suffix: str = "…") -> str:
    text = (text or "").strip()
    if len(text) <= length:
        return text
    return text[: max(1, length - len(suffix))].rstrip() + suffix


def squeeze(text: str) -> str:
    """Single-line lowercase text for matching."""
    return re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е")).strip()


def canonicalize_url(url: str, *, strip_tracking: bool = True) -> str:
    """Normalize a URL for deduplication without changing its destination."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    scheme = (parts.scheme or "https").lower()
    if scheme == "http":
        scheme = "https"
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    netloc = host + (f":{port}" if port and port not in (80, 443) else "")
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/":
        path = path.rstrip("/")
    query = parts.query
    if strip_tracking and query:
        pairs = [
            (k, v)
            for k, v in parse_qsl(query, keep_blank_values=True)
            if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
        ]
        pairs.sort()
        query = urlencode(pairs)
    fragment = "" if strip_tracking else parts.fragment
    return urlunsplit((scheme, netloc, path, query, fragment))


def content_hash(title: str, body: str) -> str:
    payload = squeeze(f"{title}\n{body}")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SUPPORTED_LANGUAGES = {"ru", "en"}

# Stop-word profiles used to distinguish English from other Latin-script
# languages (German, French, Spanish, ...) and Russian from Ukrainian/Bulgarian.
# Content-based detection: never relies on the site language or country.
_EN_PROFILE = {
    "the", "and", "for", "with", "need", "needed", "looking", "look", "you", "your", "we", "are",
    "is", "to", "of", "in", "on", "my", "our", "can", "someone", "somebody", "anyone", "build",
    "website", "site", "budget", "project", "have", "has", "this", "that", "will", "be", "please",
    "contact", "developer", "developers", "freelancer", "designer", "programmer", "bot", "app",
    "application", "automation", "parser", "script", "fix", "bug", "hire", "hiring", "paid",
    "pay", "willing", "work", "job", "task", "price", "cost", "how", "much", "what", "who",
    "where", "when", "why", "it", "its", "not", "but", "if", "from", "by", "at", "as", "or",
    "an", "am", "was", "were", "they", "them", "their", "there", "here", "about", "into", "up",
    "out", "just", "also", "more", "some", "any", "all", "one", "two", "like", "want", "would",
    "could", "should", "must", "does", "do", "did", "done", "get", "got", "make", "made", "use",
    "using", "used", "new", "now", "today", "tomorrow", "week", "month", "days", "time", "help",
    "hello", "hi", "thanks", "thank", "regards", "message", "dm", "email", "reply", "post",
    "startup", "business", "store", "shop", "online", "store", "ecommerce", "data", "api",
    "integration", "integrate", "existing", "details", "requirements", "experience", "skills",
    "team", "small", "simple", "custom", "ready", "start", "send", "share", "able", "interested",
    "someone", "everything", "something", "really", "very", "well", "good", "great", "best",
}
_LATIN_PROFILES: dict[str, set[str]] = {
    "de": {
        "und", "der", "die", "das", "den", "dem", "des", "ich", "wir", "sie", "er", "es", "ist",
        "sind", "bin", "für", "mit", "nicht", "auch", "auf", "aus", "bei", "nach", "von", "zu",
        "ein", "eine", "einen", "einem", "einer", "suche", "brauche", "benötige", "entwickler",
        "programmierer", "website", "webseite", "projekt", "bitte", "kontakt", "können", "wäre",
        "sehr", "noch", "schon", "aber", "oder", "wenn", "dass", "wie", "was", "wer", "wir",
        "mein", "meine", "unser", "unsere", "zahlen", "budget", "preis", "kosten", "stunden",
        "arbeit", "auftrag", "dringend", "heute", "morgen", "woche", "monat", "vielen", "dank",
    },
    "fr": {
        "le", "la", "les", "des", "du", "de", "un", "une", "et", "est", "sont", "je", "nous",
        "vous", "il", "elle", "pour", "avec", "sans", "dans", "sur", "pas", "mais", "ou", "qui",
        "que", "quoi", "cherche", "recherche", "besoin", "développeur", "developpeur",
        "programmeur", "site", "projet", "merci", "bonjour", "contact", "pouvez", "voudrais",
        "souhaite", "budget", "prix", "coût", "travail", "mission", "urgent", "aujourd", "hui",
        "semaine", "mois", "mon", "ma", "mes", "notre", "votre", "faire", "créer", "creer", "refaire",
    },
    "es": {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "y", "es", "son",
        "estoy", "estamos", "para", "con", "sin", "en", "por", "que", "como", "pero", "más",
        "busco", "necesito", "requiero", "desarrollador", "programador", "página", "pagina",
        "sitio", "web", "proyecto", "presupuesto", "precio", "hola", "gracias", "contacto",
        "puede", "pueden", "quiero", "trabajo", "urgente", "hoy", "semana", "mes", "mi", "nuestro",
        "hacer", "crear", "presupuesto", "dólares", "dolares", "pesos", "por", "favor",
    },
    "pt": {
        "o", "a", "os", "as", "um", "uma", "de", "do", "da", "e", "é", "são", "estou", "para",
        "com", "sem", "em", "por", "que", "como", "mas", "mais", "preciso", "procuro", "busco",
        "desenvolvedor", "programador", "site", "projeto", "orçamento", "orcamento", "preço",
        "olá", "ola", "obrigado", "contato", "pode", "quero", "trabalho", "urgente", "hoje",
        "semana", "mês", "mes", "meu", "minha", "nosso", "fazer", "criar",
    },
    "it": {
        "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "del", "e", "è", "sono",
        "per", "con", "senza", "in", "su", "che", "come", "ma", "più", "cerco", "bisogno",
        "sviluppatore", "programmatore", "sito", "progetto", "preventivo", "prezzo", "ciao",
        "grazie", "contatto", "può", "voglio", "lavoro", "urgente", "oggi", "settimana", "mese",
        "mio", "mia", "nostro", "fare", "creare",
    },
    "nl": {
        "de", "het", "een", "en", "van", "ik", "wij", "je", "u", "is", "zijn", "voor", "met",
        "zonder", "in", "op", "niet", "maar", "of", "die", "dat", "wat", "wie", "zoek", "zoeken",
        "nodig", "ontwikkelaar", "programmeur", "website", "project", "budget", "prijs", "hallo",
        "bedankt", "contact", "kunnen", "wil", "graag", "werk", "vandaag", "week", "maand",
        "mijn", "onze", "maken", "bouwen", "dringend",
    },
    "pl": {
        "i", "w", "na", "z", "do", "nie", "się", "sie", "jest", "są", "sa", "dla", "od", "po",
        "jak", "co", "kto", "szukam", "potrzebuję", "potrzebuje", "programista", "programisty",
        "developer", "strona", "strony", "projekt", "budżet", "budzet", "cena", "cześć", "czesc",
        "dziekuje", "dziękuję", "kontakt", "może", "mozna", "chcę", "chce", "praca", "pilne",
        "dzisiaj", "tydzień", "tydzien", "miesiąc", "miesiac", "mój", "moj", "nasz", "zrobić",
        "zrobic", "create",
    },
    "tr": {
        "ve", "bir", "bu", "için", "icin", "ile", "de", "da", "ne", "ben", "biz", "sen", "siz",
        "var", "yok", "arıyorum", "ariyorum", "lazım", "lazim", "gerekiyor", "geliştirici",
        "gelistirici", "yazılımcı", "yazilimci", "site", "proje", "bütçe", "butce", "fiyat",
        "merhaba", "teşekkürler", "tesekkurler", "iletişim", "iletisim", "yapmak", "istiyorum",
        "acil", "bugün", "bugun", "hafta", "ay",
    },
    "id": {
        "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "tanpa", "ini", "itu", "saya",
        "kami", "kita", "anda", "adalah", "tidak", "butuh", "mencari", "cari", "pengembang",
        "developer", "website", "proyek", "anggaran", "harga", "halo", "terima", "kasih",
        "kontak", "bisa", "ingin", "kerja", "hari", "minggu", "bulan", "buat", "membuat",
    },
    "vi": {
        "và", "la", "là", "của", "cho", "với", "không", "có", "tôi", "chúng", "cần", "tìm",
        "thuê", "lập", "trình", "viên", "website", "dự", "án", "ngân", "sách", "giá", "xin",
        "chào", "cảm", "ơn", "liên", "hệ", "có", "thể", "làm", "hôm", "nay", "tuần", "tháng",
    },
}
_RU_WORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все", "она",
    "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее",
    "мне", "было", "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда",
    "даже", "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас",
    "нибудь", "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может",
    "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была",
    "сам", "чтоб", "без", "будто", "чего", "раз", "тоже", "себе", "под", "будет", "ж", "тогда",
    "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним", "здесь", "этом",
    "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем", "всех",
    "никогда", "можно", "при", "наконец", "два", "об", "другой", "хоть", "после", "над", "больше",
    "тот", "через", "эти", "нас", "про", "всего", "них", "какая", "много", "разве", "скую",
    "ищу", "нужен", "нужна", "нужно", "нужны", "ищем", "требуется", "разработчик", "разработчика",
    "программист", "программиста", "исполнитель", "исполнителя", "сайт", "сайта", "бот", "бота",
    "проект", "проекта", "бюджет", "рублей", "руб", "работа", "работы", "сделать", "создать",
    "разработать", "написать", "настроить", "помощь", "помогите", "посоветуйте", "подскажите",
    "здравствуйте", "привет", "пожалуйста", "спасибо", "цена", "стоимость", "срок", "сроки",
    "опыт", "знание", "требования", "связаться", "напишите", "пишите", "контакты", "телеграм",
    "телеграмм", "автоматизация", "автоматизировать", "парсер", "интеграция", "доработка",
    "интернет", "магазин", "магазина", "компания", "клиент", "клиенты", "заказ", "заказы",
    "фрилансер", "фрилансера", "подрядчик", "подрядчика", "специалист", "специалиста",
    "оплата", "оплачу", "заплатить", "готов", "есть", "сегодня", "завтра", "неделя", "недели",
    "месяц", "дней", "дня", "час", "часов", "срочно", "срочный", "важно",
}
_UK_WORDS = {
    "і", "й", "у", "в", "на", "що", "як", "не", "з", "зі", "до", "від", "для", "та", "або",
    "але", "це", "цей", "ця", "ці", "він", "вона", "вони", "ми", "ви", "я", "мене", "нам",
    "вам", "їх", "його", "її", "свій", "своя", "свої", "шукаю", "шукаємо", "потрібно",
    "потрібен", "потрібна", "потрібні", "розробник", "розробника", "програміст", "програміста",
    "виконавець", "виконавця", "сайт", "сайту", "сайтів", "бот", "бота", "проєкт", "проект",
    "проєкту", "бюджет", "гривень", "гривні", "грн", "робота", "роботи", "зробити", "створити",
    "розробити", "написати", "налаштувати", "допомога", "допоможіть", "порадьте", "підкажіть",
    "вітаю", "привіт", "будь", "ласка", "дякую", "ціна", "вартість", "термін", "терміни",
    "досвід", "знання", "вимоги", "зв'язатися", "напишіть", "пишіть", "контакти", "телеграм",
    "автоматизація", "автоматизувати", "парсер", "інтеграція", "доопрацювання", "магазин",
    "магазину", "компанія", "клієнт", "клієнти", "замовлення", "замовлень", "фрілансер",
    "підрядник", "фахівець", "оплата", "заплатити", "готовий", "є", "сьогодні", "завтра",
    "тиждень", "тижні", "місяць", "днів", "дня", "годин", "терміново", "важливо", "хочу",
    "хочемо", "може", "можете", "хто", "скільки", "коштує", "коштуватиме",
}
_OTHER_SCRIPT_RE = re.compile(r"[\u0370-\u03FF\u0590-\u06FF\u0900-\u097F\u0E00-\u0E7F\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")

# Extra English / domain words: English-speaking buyers write "need a dev",
# "website redesign", "fix bugs", "Shopify store" etc. in very short posts.
_EN_PROFILE |= {
    "web", "websites", "sites", "landing", "page", "pages", "scrape", "scraper", "scraping",
    "code", "coding", "software", "platform", "mobile", "android", "ios", "python", "javascript",
    "react", "node", "sql", "database", "shopify", "woocommerce", "wordpress", "plugin", "api",
    "apis", "backend", "frontend", "fullstack", "ecommerce", "e-commerce", "store", "online",
    "startup", "saas", "seo", "marketing", "hosting", "migration", "maintenance", "support",
    "debugging", "testing", "deploy", "deployment", "setup", "configure", "customize", "custom",
    "redesign", "rebuild", "migrate", "integrate", "integration", "automate", "bot",
    "bots", "telegram", "script", "scripts", "parser", "parsers", "theme", "template",
    "seeking", "wanted", "paid", "paying", "payment", "usd", "dollars", "hourly", "fixed",
    "quote", "quotes", "estimate", "urgent", "asap", "immediately", "deadline", "quick", "simple",
    "fixing", "bugs", "issues", "errors", "error", "broken", "working", "doesn", "doesnt",
    "don", "dont", "reach", "reply", "pm", "interested", "experienced", "expert", "skills",
    "gig", "assist", "building", "creating", "develop", "developing", "making", "designing",
}

_LATIN_DOMAIN_EXTRA: dict[str, set[str]] = {
    "de": {"webseite", "webseiten", "entwickler", "entwickeln", "programmierer", "brauche", "suche", "händler", "onlineshop", "shop", "automatisierung", "skript", "bots", "hallo", "danke", "bitte", "dringend", "preis", "kosten", "bezahlen", "zahlen", "stunden", "stunde", "euro", "seite", "seiten", "reparieren", "fehler", "beheben", "einrichten", "schnittstelle", "software", "technik", "firma", "unternehmen", "kunde", "kunden"},
    "fr": {"sites", "web", "développeur", "developpeur", "développeuse", "programmeur", "cherche", "recherche", "besoin", "voudrais", "souhaite", "pouvez", "pouvez-vous", "merci", "bonjour", "salut", "prix", "coût", "cout", "euros", "dollars", "payer", "paiement", "refonte", "créer", "creer", "corriger", "bug", "bugs", "problème", "probleme", "intégration", "integration", "automatisation", "boutique", "magasin", "entreprise", "client", "clients", "urgent", "rapidement", "devis", "tarif", "heures", "jours"},
    "es": {"sitio", "sitios", "página", "pagina", "páginas", "paginas", "web", "desarrollador", "desarrolladora", "programador", "busco", "necesito", "requiero", "quiero", "presupuesto", "precio", "precios", "costo", "coste", "dólares", "dolares", "euros", "pagar", "pago", "página", "crear", "hacer", "corregir", "error", "errores", "arreglar", "tienda", "online", "empresa", "negocio", "cliente", "clientes", "urgente", "gracias", "hola", "favor", "cuánto", "cuanto", "cuesta", "cotización", "cotizacion", "integrar", "integración", "automatizar", "automatización", "script", "scripts", "bot", "bots", "app", "aplicación", "aplicacion"},
    "pt": {"site", "sites", "página", "pagina", "desenvolvedor", "programador", "procuro", "preciso", "busco", "quero", "orçamento", "orcamento", "preço", "preco", "custo", "dólares", "dolares", "reais", "euros", "pagar", "pagamento", "projeto", "criar", "fazer", "corrigir", "erro", "erros", "loja", "online", "empresa", "negócio", "negocio", "cliente", "clientes", "urgente", "obrigado", "olá", "ola", "favor", "quanto", "custa", "integrar", "integração", "integracao", "automatizar", "automação", "automacao", "script", "scripts", "bot", "bots", "app", "aplicativo"},
    "it": {"sito", "siti", "pagina", "web", "sviluppatore", "programmatore", "cerco", "bisogno", "vorrei", "voglio", "preventivo", "prezzo", "costo", "euro", "euros", "dollari", "pagare", "pagamento", "progetto", "creare", "fare", "correggere", "errore", "errori", "sistemare", "negozio", "online", "azienda", "impresa", "cliente", "clienti", "urgente", "grazie", "ciao", "salve", "favore", "quanto", "costa", "integrare", "integrazione", "automatizzare", "automazione", "script", "bot", "app", "applicazione"},
    "nl": {"website", "websites", "web", "ontwikkelaar", "programmeur", "zoek", "zoeken", "nodig", "wil", "graag", "prijs", "kosten", "euro", "betalen", "betaling", "project", "maken", "bouwen", "aanpassen", "fout", "fouten", "oplossen", "repareren", "winkel", "webshop", "online", "bedrijf", "klant", "klanten", "dringend", "vandaag", "bedankt", "hallo", "hoi", "hoeveel", "kost", "integreren", "integratie", "automatiseren", "automatisering", "script", "bot", "app", "applicatie"},
    "pl": {"strona", "strony", "stronę", "strone", "www", "web", "programista", "programistę", "programiste", "szukam", "potrzebuję", "potrzebuje", "chcę", "chce", "budżet", "budzet", "cena", "cenę", "cene", "koszt", "złotych", "zlotych", "dolarów", "dolarow", "euro", "zapłacić", "zaplacic", "płatność", "platnosc", "projekt", "zrobić", "zrobic", "stworzyć", "stworzyc", "naprawić", "naprawic", "błąd", "blad", "błędy", "bledy", "sklep", "internetowy", "firma", "klient", "klienci", "pilne", "dzisiaj", "dzień", "dzien", "dziękuję", "dziekuje", "cześć", "czesc", "proszę", "prosze", "ile", "kosztuje", "integracja", "zintegrować", "automatyzacja", "automatyzować", "skrypt", "bot", "aplikacja"},
    "tr": {"site", "sitesi", "web", "geliştirici", "gelistirici", "yazılımcı", "yazilimci", "programcı", "programci", "arıyorum", "ariyorum", "lazım", "lazim", "gerekiyor", "istiyorum", "bütçe", "butce", "fiyat", "ücret", "ucret", "lira", "dolar", "euro", "ödeme", "odeme", "ödemek", "odemek", "proje", "yapmak", "yaptırmak", "yaptirmak", "oluşturmak", "olusturmak", "düzeltmek", "duzeltmek", "hata", "hatalar", "mağaza", "magaza", "şirket", "sirket", "müşteri", "musteri", "acil", "bugün", "bugun", "yarın", "yarin", "merhaba", "teşekkürler", "tesekkurler", "lütfen", "lutfen", "kadar", "entegrasyon", "otomasyon", "script", "bot", "uygulama"},
    "id": {"situs", "website", "web", "pengembang", "developer", "programmer", "mencari", "cari", "butuh", "membutuhkan", "ingin", "mau", "anggaran", "budget", "harga", "biaya", "dolar", "rupiah", "bayar", "pembayaran", "proyek", "projek", "buat", "membuat", "membangun", "perbaiki", "perbaikan", "kesalahan", "error", "toko", "online", "perusahaan", "bisnis", "pelanggan", "klien", "segera", "hari", "besok", "halo", "terima", "kasih", "tolong", "berapa", "integrasi", "otomasi", "skrip", "bot", "aplikasi"},
    "vi": {"trang", "web", "website", "lập", "trình", "viên", "tìm", "cần", "thuê", "ngân", "sách", "giá", "phí", "đô", "vnd", "triệu", "thanh", "toán", "dự", "án", "làm", "tạo", "xây", "dựng", "sửa", "lỗi", "cửa", "hàng", "online", "công", "ty", "doanh", "nghiệp", "khách", "gấp", "hôm", "nay", "mai", "xin", "chào", "cảm", "ơn", "vui", "lòng", "bao", "nhiêu", "tích", "hợp", "tự", "động", "hóa", "script", "bot", "ứng", "dụng"},
}
for _lang, _extra in _LATIN_DOMAIN_EXTRA.items():
    _LATIN_PROFILES[_lang] = set(_LATIN_PROFILES.get(_lang, set())) | _extra

# Cyrillic profiles. Shared domain words (сайт, разработчик, бюджет) are
# deliberately NOT the deciding signals: they exist in Russian, Ukrainian,
# Bulgarian, Serbian. Function words and language-specific spellings are.
_CYR_PROFILES: dict[str, set[str]] = {
    "ru": {
        "ищу", "ищем", "ищет", "ищут", "нужен", "нужна", "нужно", "нужны", "нуждаюсь", "требуется",
        "требуются", "есть", "будет", "было", "были", "был", "была", "быть", "может",
        "можете", "можем", "могу", "можешь", "можно", "сделать", "сделайте", "сделаю", "создать",
        "создание", "создания", "разработать", "разработка", "разработки", "разработку", "написать",
        "настроить", "настрою", "помогите", "помочь", "помощь", "посоветуйте", "подскажите",
        "кто-нибудь", "кто-то", "кто", "что", "чтобы", "чтоб", "потому", "поэтому",
        "почему", "зачем", "куда", "откуда", "сколько", "стоит", "стоить", "цена", "цены",
        "стоимость", "стоимости", "бюджет", "бюджета", "рублей", "рублях", "рубль",
        "руб", "тысяч", "тыс", "долларов", "доллары", "баксов", "уе", "оплата", "оплачу", "оплатить",
        "заплатить", "заплачу", "платно", "платная", "готов", "готова", "готовы", "срочно", "срочный",
        "срочная", "срок", "сроки", "сегодня", "завтра", "вчера", "неделя", "недели", "месяц", "месяца",
        "дней", "дня", "день", "час", "часа", "часов", "пожалуйста", "здравствуйте", "здравствуй",
        "привет", "добрый", "доброе", "спасибо", "благодарю", "хочу", "хотим", "хотел",
        "хотела", "хотелось", "надо", "имею", "имеем", "имеется", "нет", "нету", "не", "ни", "бы",
        "же", "ли", "вот", "тут", "там", "здесь", "уже", "еще", "ещё", "только", "даже",
        "очень", "более", "менее", "также", "тоже", "сейчас", "теперь", "потом", "всегда", "никогда",
        "иногда", "часто", "вместе", "свой", "своя", "свои", "свое", "своё", "своих", "своей",
        "своего", "наш", "наша", "наши", "наше", "нашей", "нашего", "ваш", "ваша", "ваши", "ваше",
        "вашей", "вашего", "мой", "моя", "мои", "мое", "моё", "моей", "моего", "мне", "меня",
        "мной", "тебя", "тебе", "тобой", "нас", "нам", "нами", "вас", "вам", "вами", "их", "им",
        "ими", "него", "нему", "ним", "нем", "нём", "нее", "неё", "ней", "его", "ему", "ей", "ее",
        "они", "оно", "она", "он", "мы", "вы", "ты", "я", "себя", "себе", "собой", "который",
        "которая", "которое", "которые", "которого", "которой", "которых", "которым", "которую",
        "какой", "какая", "какое", "какие", "какого", "каких", "какую", "где", "когда", "как",
        "если", "пока", "после", "перед", "между", "через", "около", "возле", "вокруг", "вместо",
        "кроме", "либо", "или", "нибудь", "кое", "разработчик", "разработчика", "разработчику",
        "программист", "программиста", "программисту", "исполнитель", "исполнителя", "исполнителю",
        "фрилансер", "фрилансера", "фрилансеру", "подрядчик", "подрядчика", "подрядчику", "специалист",
        "специалиста", "специалисту", "сотрудник", "сотрудника", "веб", "сайт", "сайта", "сайте",
        "сайту", "сайтом", "бот", "бота", "боте", "боту", "ботом", "ботов", "приложение", "приложения",
        "проект", "проекта", "проекте", "проекту", "задача", "задачи", "задачу", "работа", "работы",
        "работу", "услуги", "услуг", "компания", "компании", "магазин", "магазина", "клиент", "клиенты",
        "клиентов", "заказ", "заказа", "заказы", "заказов", "продажи", "продаж", "товар", "товаров",
        "интеграция", "интеграции", "автоматизация", "автоматизации", "автоматизировать", "парсер",
        "парсера", "скрипт", "скрипта", "скриптов", "доработка", "доработки", "доработать", "исправить",
        "исправление", "ошибка", "ошибки", "ошибок", "баг", "баги", "багов", "верстка", "верстки",
        "дизайн", "дизайна", "телеграм", "телеграмм", "телеграма", "телеграм-бот", "телеграм-бота",
        "почта", "почту", "имейл", "напишите", "пишите", "связаться", "контакты", "контакт",
        "обсудим", "обсудить", "деталей", "деталям", "подробности", "подробнее", "ответьте",
        "отзовитесь", "посмотрите", "оцените", "оценка", "смета", "смету", "предложение",
        "предложения", "коммерческое", "работаю", "работает", "работают", "делаю", "делает",
        "делаем", "умею", "умеет", "умеем", "знаю", "знает", "знаем", "опыт", "опыта", "опытом",
        "портфолио", "резюме", "требования", "требований", "обязанности", "вакансия", "вакансии",
        "штат", "постоянную", "зарплата", "оклад",
    },
    "uk": {
        "шукаю", "шукаємо", "шукає", "шукають", "потрібен", "потрібна", "потрібно", "потрібні",
        "треба", "потрібую", "потребую", "може", "можете", "можемо", "можу", "можеш", "можна",
        "зробити", "зробіть", "створити", "створення", "розробити", "розробка", "розробки",
        "написати", "налаштувати", "допомогти", "допомога", "допоможіть", "порадьте", "підкажіть",
        "хтось", "хто-небудь", "скільки", "коштує", "коштуватиме", "вартість", "вартості", "ціна",
        "ціни", "бюджет", "бюджету", "гривень", "гривні", "гривня", "грн", "доларів", "долари",
        "євро", "оплата", "оплатити", "заплатити", "заплачу", "платно", "готовий", "готова",
        "готові", "терміново", "терміновий", "термін", "терміни", "сьогодні", "завтра", "вчора",
        "тиждень", "тижні", "тижня", "місяць", "місяця", "днів", "дня", "день", "година", "години",
        "годин", "будь", "ласка", "будьте", "ласкаві", "вітаю", "привіт", "добрий", "доброго",
        "доброї", "дякую", "дякуємо", "хочу", "хочемо", "хотів", "хотіла", "хотілося", "маю",
        "маємо", "має", "є", "немає", "нема", "як", "що", "щоб", "якщо", "коли", "де", "куди",
        "звідки", "чому", "тому", "для", "від", "до", "з", "зі", "із", "на", "у", "в", "про", "при",
        "без", "під", "над", "між", "через", "після", "перед", "але", "або", "чи", "так", "ні", "не",
        "також", "тільки", "лише", "вже", "ще", "дуже", "більш", "менш", "зараз", "тепер", "потім",
        "завжди", "ніколи", "іноді", "часто", "разом", "свій", "своя", "свої", "своє", "своїх",
        "своєї", "свого", "наш", "наша", "наші", "наше", "нашої", "нашого", "ваш", "ваша", "ваші",
        "ваше", "вашої", "вашого", "мій", "моя", "мої", "моє", "моєї", "мого", "мене", "мені", "мною",
        "тебе", "тобі", "тобою", "нас", "нам", "нами", "вас", "вам", "вами", "їх", "їм", "ними",
        "його", "йому", "ним", "нього", "її", "їй", "неї", "ней", "вони", "воно", "вона", "він", "ми",
        "ви", "ти", "я", "себе", "собі", "собою", "який", "яка", "яке", "які", "якого", "якої",
        "яких", "якому", "яку", "котрий", "котра", "котре", "котрі", "хто", "чий", "чия", "чиє",
        "чиї", "цей", "ця", "це", "ці", "цього", "цієї", "цих", "цьому", "цю", "той", "та", "те",
        "ті", "того", "тої", "тих", "такий", "така", "таке", "такі", "стільки", "розробник",
        "розробника", "розробнику", "програміст", "програміста", "програмісту", "виконавець",
        "виконавця", "виконавцю", "фрилансер", "фрилансера", "підрядник", "підрядника", "фахівець",
        "фахівця", "спеціаліст", "спеціаліста", "співробітник", "співробітника", "веб", "сайт",
        "сайту", "сайти", "сайтів", "бот", "бота", "боти", "ботів", "застосунок", "застосунку",
        "додаток", "додатка", "проєкт", "проєкту", "проєкти", "проект", "проекту", "проекти", "завдання",
        "завданню", "задачі", "робота", "роботи", "роботу", "послуги", "послуг", "компанія", "компанії",
        "магазин", "магазину", "магазини", "клієнт", "клієнти", "клієнтів", "замовлення", "замовлень",
        "продажі", "продажів", "товар", "товарів", "інтеграція", "інтеграції", "автоматизація",
        "автоматизації", "автоматизувати", "парсер", "парсера", "скрипт", "скрипта", "скриптів",
        "доопрацювання", "доопрацювати", "виправити", "виправлення", "помилка", "помилки", "помилок",
        "баг", "баги", "багів", "верстка", "верстки", "дизайн", "дизайну", "телеграм", "телеграма",
        "пошта", "пошту", "напишіть", "пишіть", "зв'язатися", "контакти", "контакт", "обговоримо",
        "обговорити", "подробиці", "деталі", "деталей", "відгукніться", "подивіться", "оцініть",
        "оцінка", "кошторис", "пропозиція", "пропозиції", "комерційна", "працюю", "працює",
        "працюють", "роблю", "робить", "робимо", "вмію", "вміє", "вміємо", "знаю", "знає", "знаємо",
        "досвід", "досвіду", "досвідом", "портфоліо", "резюме", "вимоги", "вимог", "обов'язки",
        "вакансія", "вакансії", "штат", "постійну", "зарплата", "оклад",
    },
    "bg": {
        "търся", "търсим", "търсите", "търсят", "търсеше", "търсих", "нуждая", "нуждаем", "нуждаеш",
        "нуждаят", "трябва", "трябваше", "искам", "искаме", "искате", "искат", "искаше",
        "бих", "бихме", "бихте", "биха", "ще", "би", "съм", "сме", "сте", "са", "бях", "бе", "беше",
        "бяхме", "бяхте", "бяха", "имам", "имаме", "имате", "имат", "имаше", "нямам", "няма",
        "нямаше", "мога", "можем", "можете", "могат", "можеше", "моля", "молим", "помогнете", "помощ",
        "помогни", "препоръчайте", "предложете", "посъветвайте", "здравейте", "здравей", "добър",
        "добро", "добра", "добре", "благодаря", "благодарим", "мерси", "как", "какво", "какъв", "каква",
        "какви", "кой", "коя", "кое", "кои", "който", "която", "което", "които", "където", "когато",
        "ако", "защото", "затова", "защо", "къде", "накъде", "откъде", "колко", "но", "или", "и", "за",
        "на", "от", "до", "с", "със", "в", "във", "по", "при", "през", "след", "преди", "без", "под",
        "над", "между", "около", "срещу", "чрез", "този", "тази", "това", "тези", "онзи", "онази",
        "онова", "онези", "такъв", "такава", "такова", "такива", "един", "една", "едно", "едни", "много",
        "малко", "повече", "по-малко", "вече", "още", "само", "също", "тук", "там", "сега", "днес",
        "утре", "вчера", "се", "си", "го", "я", "ги", "ме", "те", "ни", "ви", "им", "му", "й", "аз",
        "ти", "той", "тя", "то", "ние", "вие", "мен", "теб", "него", "нея", "нас", "вас", "тях",
        "ми", "разработчик", "разработчика", "разработчици", "програмист", "програмиста", "програмисти",
        "изпълнител", "изпълнителя", "изпълнители", "фрилансер", "фрилансера", "подизпълнител",
        "специалист", "специалиста", "специалисти", "служител", "служителя", "уеб", "сайт", "сайта",
        "сайтове", "сайтът", "бот", "бота", "ботове", "ботът", "приложение", "приложението", "приложения",
        "проект", "проекта", "проекти", "проектът", "задача", "задачата", "задачи", "работа", "работата",
        "работи", "услуга", "услуги", "услугите", "компания", "компанията", "фирма", "фирмата",
        "магазин", "магазина", "магазини", "магазинът", "клиент", "клиенти", "клиентите", "поръчка",
        "поръчки", "поръчката", "продажби", "продажбите", "стоки", "стока", "интеграция", "интеграцията",
        "автоматизация", "автоматизацията", "автоматизиране", "парсер", "парсера", "скрипт", "скрипта",
        "скриптове", "доработка", "доработки", "доработване", "поправяне", "поправи", "оправяне",
        "грешка", "грешки", "грешката", "бъг", "бъгове", "верстка", "дизайн", "дизайна", "телеграм",
        "имейл", "поща", "пощата", "пишете", "напишете", "свържете", "контакти", "контакт",
        "цена", "цената", "цени", "стойност", "стойността", "бюджет", "бюджета", "бюджети", "лева",
        "лев", "лв", "долара", "долари", "евро", "евра", "рубла", "рубли", "плащане", "плащания",
        "заплатя", "заплащане", "платено", "готов", "готова", "готови", "спешно", "спешен", "спешна",
        "срок", "срокове", "срокът", "утре", "седмица", "седмици", "месец", "месеца", "дни", "ден",
        "дена", "час", "часа", "часове", "хочу", "хотим", "обсъдим", "обсъди", "подробности", "детайли",
        "отговорете", "отзовите", "вижте", "оценете", "оферта", "офертата", "предложение",
        "предложения", "търговско", "работя", "работят", "правя", "прави", "правим", "умея", "умее",
        "умеем", "зная", "знае", "знаем", "опит", "опита", "опитът", "портфолио", "резюме",
        "изисквания", "изискванията", "задължения", "вакансия", "вакансии", "щат", "щата", "заплата",
        "заплатата", "хонорар", "хонорара", "хоноруван", "изработка", "изработката", "създаване",
        "създаването", "направа", "направата", "изграждане", "изграждането", "поддръжка", "поддръжката",
        "настройка", "настройката", "настрои", "конфигуриране", "интегриране", "свързване", "внедряване",
        "онлайн", "електронен", "електронна", "електронни", "българия", "български", "софия", "пловдив",
        "варна", "бургас", "русе", "плевен", "добрич", "сливен", "бизнес", "бизнеса", "стартъп",
        "предприятие", "предприятието", "частно", "лице", "физическо", "юридическо", "трябват",
        "необходим", "необходима", "необходимо", "необходими", "необходимост", "агенция", "агенцията",
        "фрийлансър", "фрилансър", "уебсайт", "уебсайтът", "уебсайта", "уебсайтове", "уебът", "текст",
        "текстове", "съдържание", "качване", "качени", "продукти", "продукт", "каталог", "каталога",
        "кошница", "поръчки", "доставка", "доставки", "плащания", "плащане", "интернет", "обадете",
        "телефон", "телефона", "имейла", "пощата", "веднага", "незабавно", "срочно", "тази", "месеци",
        "търсите", "търсят", "нуждаят", "трябваше",
    },
    "be": {
        "шукаю", "шукаем", "шукае", "шукаюць", "патрэбен", "патрэбна", "патрэбны", "трэба",
        "магу", "можам", "можаце", "можна", "зрабіць", "зрабіце", "стварыць", "стварэнне", "распрацаваць",
        "распрацоўка", "напісаць", "наладаваць", "дапамагчы", "дапамога", "дапамажыце", "парайце",
        "падкажыце", "хтосьці", "хто-небудзь", "колькі", "каштуе", "кошт", "цана", "цаны", "бюджэт",
        "бюджэту", "рублёў", "долараў", "еўра", "аплата", "аплаціць", "заплаціць", "платна",
        "гатовы", "гатовая", "гатовыя", "тэрмінова", "тэрмін", "тэрміны", "сёння", "заўтра", "учора",
        "тыдзень", "тыдні", "месяц", "месяца", "дзён", "дня", "дзень", "гадзіна", "гадзіны", "гадзін",
        "калі", "ласка", "будзь", "будзьце", "вітаю", "прывітанне", "добры", "добрай", "дзякуй",
        "дзякуем", "хачу", "хочам", "хацеў", "хацела", "маю", "маем", "мае", "ёсць", "няма", "як", "што",
        "каб", "дзе", "куды", "адкуль", "чаму", "таму", "для", "ад", "да", "з", "са", "на", "у",
        "ў", "пра", "пры", "без", "пад", "над", "паміж", "праз", "пасля", "перад", "але", "або", "ці",
        "так", "не", "таксама", "толькі", "ўжо", "яшчэ", "вельмі", "зараз", "цяпер", "потым", "заўсёды",
        "ніколі", "часта", "разам", "свой", "свая", "свае", "сваіх", "сваёй", "свайго", "наш", "наша",
        "нашы", "нашай", "нашага", "ваш", "ваша", "вашы", "вашай", "вашага", "мой",
        "мая", "маёй", "майго", "мяне", "мне", "мной", "цябе", "табе", "табой", "нас", "нам",
        "намі", "вас", "вам", "вамі", "іх", "ім", "імі", "яго", "яму", "яна", "яе", "ёй", "яны",
        "яно", "мы", "вы", "ты", "я", "сябе", "сабе", "сабой", "які", "якая", "якое", "якія", "якога",
        "якой", "якіх", "якому", "якую", "каторы", "каторая", "каторае", "каторыя", "хто", "чый",
        "чыя", "чыё", "чые", "гэты", "гэтая", "гэта", "гэтыя", "гэтага", "гэтай", "гэтых", "гэтаму",
        "гэтую", "той", "тая", "тое", "тыя", "таго", "тых", "таму", "тую", "такі", "такая",
        "такое", "такія", "столькі", "распрацоўшчык", "распрацоўшчыка", "праграміст",
        "праграміста", "выканаўца", "фрылансер", "фрылансера", "падрядчык", "падрядчыка",
        "спецыяліст", "спецыяліста", "супрацоўнік", "супрацоўніка", "вэб", "сайт", "сайта", "сайты",
        "сайтаў", "бот", "бота", "боты", "ботаў", "праграма", "праграмы", "прыкладанне", "прыкладання",
        "праект", "праекта", "праекты", "праектаў", "задача", "задачы", "задачу", "праца", "працы",
        "працу", "паслугі", "паслуг", "кампанія", "кампаніі", "магазін", "магазіна", "кліент", "кліенты",
        "кліентаў", "заказ", "заказа", "заказы", "заказаў", "продажы", "продажаў", "тавар", "тавараў",
        "інтэграцыя", "інтэграцыі", "аўтаматызацыя", "аўтаматызаваць", "парсер", "парсера", "скрыпт",
        "скрыпта", "дапрацоўка", "дапрацаваць", "выправіць", "выпраўленне", "памылка", "памылкі",
        "памылак", "баг", "багі", "багаў", "вёрстка", "дызайн", "тэлеграм", "пошта", "пошту",
        "напішыце", "пішыце", "звязацца", "кантакты", "кантакт", "абмяркуем", "абмеркаваць",
        "падрабязнасці", "дэталі", "адгукніцеся", "дапамажыце", "парайце", "падкажыце", "паглядзіце",
        "ацаніце", "ацэнка", "каштарыс", "прапанова", "прапановы", "камерцыйная", "працую", "працуе",
        "працуюць", "раблю", "робіць", "робім", "умею", "умее", "умеем", "ведаю", "ведае", "ведаем",
        "вопыт", "вопыту", "вопытам", "партфоліа", "рэзюмэ", "патрабаванні", "патрабаванняў",
        "абавязкі", "вакансія", "вакансіі", "штат", "пастаянную", "зарплата", "аклад",
    },
    "sr": {
        "тражим", "тражи", "тражите", "траже", "тражен", "потребан", "потребна", "потребно", "потребни",
        "треба", "може", "можете", "можемо", "могу", "можеш", "урадити", "урадите", "направити",
        "направи", "креирати", "креирање", "развити", "развој", "написати", "подесити", "помоћи",
        "помоћ", "помозите", "предложите", "препоручите", "неко", "неког", "нешто", "колико", "кошта",
        "цена", "цене", "буџет", "буџета", "динара", "долара", "еура", "плаћање", "платити", "плаћам",
        "плаћено", "спреман", "спремна", "спремни", "хитно", "хитан", "рок", "рокови", "данас", "сутра",
        "јуче", "недеља", "недеље", "месец", "месеца", "дана", "дан", "сат", "сата", "сати", "молим",
        "молимо", "здраво", "добар", "добро", "добра", "хвала", "захваљујем", "желим", "желимо",
        "желео", "желела", "имам", "имамо", "има", "имају", "немам", "нема", "како", "шта", "ко", "која",
        "које", "који", "коју", "којег", "којој", "којих", "којим", "где", "куда", "одакле", "зашто",
        "зато", "јер", "ако", "када", "док", "али", "или", "и", "за", "на", "од", "до", "са", "без",
        "под", "над", "између", "кроз", "после", "пре", "ово", "ова", "овај", "ову", "тог", "та", "то",
        "те", "тих", "том", "тај", "онај", "она", "оно", "они", "један", "једна", "једно", "једни",
        "много", "мало", "више", "мање", "већ", "још", "само", "такође", "овде", "тамо", "сада", "сад",
        "се", "си", "га", "ју", "их", "ме", "те", "нас", "вас", "њих", "ми", "ви", "ја", "ти", "он",
        "мене", "тебе", "њега", "ње", "развојни", "програмер", "програмера", "програмери", "извођач",
        "извођача", "извођачи", "фриленсер", "фриленсера", "подизвођач", "специјалиста",
        "специјалисти", "сарадник", "сарадника", "веб", "сајт", "сајта", "сајтови", "сајтова", "бот",
        "бота", "ботови", "ботова", "апликација", "апликације", "апликацију", "пројекат", "пројекта",
        "пројекти", "пројеката", "задатак", "задатка", "задаци", "задатака", "посао", "посла", "рад",
        "рада", "услуге", "услуга", "компанија", "компаније", "фирма", "фирме", "продавница",
        "продавнице", "онлајн", "клијент", "клијенти", "клијената", "поруџбина", "поруџбине",
        "наруџбина", "продаја", "продаје", "производа", "робе", "интеграција", "интеграције",
        "аутоматизација", "аутоматизовати", "парсер", "парсера", "скрипт", "скрипта", "дорада",
        "дораде", "поправити", "поправка", "грешка", "грешке", "баг", "багови", "верстка", "дизајн",
        "дизајна", "телеграм", "имејл", "пошта", "пошту", "пишите", "напишите", "контактирајте",
        "контакт", "контакти", "цени", "трошак", "плата", "плате", "хонорар", "хонорара", "готов",
        "готова", "готови", "седмица", "седмице", "часова", "разговарамо", "разговарати", "детаљи",
        "детаље", "одговорите", "јавите", "помозите", "погледајте", "процените", "процена", "понуда",
        "понуде", "комерцијална", "радим", "ради", "раде", "знам", "зна", "знају", "искуство",
        "искуства", "портфолио", "резуме", "захтеви", "захтева", "обавезе", "конкурс", "стално",
    },
}

_CYR_HINT_CHARS: dict[str, str] = {
    "ru": "ыэё",
    "uk": "іїєґ",
    "be": "ў",
    "sr": "јљњћђџ",
    "kk": "әғқңөұүһ",
}
_KK_PROFILE = {
    "іздеймін", "іздеп", "іздеу", "керек", "қажет", "маған", "бізге", "сайт", "сайтқа", "сайтты",
    "жасау", "жасауға", "жасайтын", "әзірлеу", "әзірлеуші", "бағдарламашы", "бағдарламашылар",
    "маман", "мамандар", "жоба", "жобаны", "жобаға", "қосымша", "қосымшаны", "бот", "ботты",
    "баға", "бағасы", "бюджет", "бюджеті", "теңге", "теңгеге", "доллар", "ақы", "төлеу", "төлем",
    "тез", "мерзім", "бүгін", "ертең", "апта", "ай", "күн", "сағат", "өтінемін", "рақмет", "сәлеметсіз",
    "сәлем", "қалай", "қанша", "тұрады", "болады", "жоқ", "бар", "осы", "бұл", "сол", "мен", "сен",
    "ол", "біз", "сіз", "олар", "саған", "оған", "сізге", "оларға", "менің", "сенің", "оның",
    "біздің", "сіздің", "олардың", "кім", "қайда", "қашан", "неге", "неліктен", "үшін", "туралы",
    "бойынша", "арқылы", "бірге", "дейін", "кейін", "бұрын", "қазір", "әр", "және", "бірақ",
    "немесе", "егер", "онда", "сонда", "мұнда", "да", "де", "та", "те", "ма", "ме", "ба", "бе",
    "па", "пе", "ғана", "қана", "өте", "көп", "аз", "үлкен", "кішкентай", "жаңа", "ескі", "жақсы",
    "дұрыс", "мүмкін", "мүмкіндік", "интернет", "дүкен", "дүкенге", "онлайн", "компания",
    "компанияға", "клиент", "клиенттер", "тапсырыс", "тапсырыстар", "өнім", "өнімдер", "сату",
    "интеграция", "автоматтандыру", "скрипт", "парсер", "телеграм", "пошта", "хат", "жазыңыз",
    "хабарласыңыз", "байланыс", "байланысу", "толығырақ", "мәлімет", "келіңіз", "көмектесіңіз",
    "ұсыныңыз", "кеңес", "бағалаңыз", "бағалау", "смета", "ұсыныс", "коммерциялық", "жұмыс",
    "жұмысқа", "істеймін", "істейді", "істейміз", "білемін", "біледі", "білеміз", "тәжірибе",
    "портфолио", "түйіндеме", "талаптар", "міндеттер", "вакансия", "штат", "тұрақты", "жалақы",
    "айлық", "программист", "веб", "веб-сайт", "чат-бот", "мобильді", "андроид", "телефон", "нөмір",
    "мекенжай", "алматы", "астана", "қазақстан", "қазақша", "орысша", "ағылшынша", "аудару",
    "аударма", "мәтін", "контент", "логотип", "верстка", "тестілеу", "жөндеу", "түзету", "қате",
    "қателер", "қатені", "ақау", "ақаулар", "жылдам", "шұғыл", "мерзімі", "күні", "уақыты", "уақыт",
}
_CYR_PROFILES["kk"] = _KK_PROFILE

# Only words that belong to exactly ONE profile count as evidence. Generic words
# shared by several Cyrillic languages (сайт, бюджет, бот, разработчик, ...) are
# ambiguous and must not outvote the actual language of the publication.
_CYR_WORD_OWNERS: dict[str, list[str]] = {}
for _lang, _profile in _CYR_PROFILES.items():
    for _word in _profile:
        _CYR_WORD_OWNERS.setdefault(_word, []).append(_lang)
_CYR_UNIQUE_WORDS: dict[str, str] = {
    word: langs[0] for word, langs in _CYR_WORD_OWNERS.items() if len(langs) == 1
}


def detect_language(text: str) -> str:
    """Content-based language detection limited to the supported languages.

    Returns "ru" (Russian), "en" (English) or "other". Ukrainian, Bulgarian,
    Belarusian, Serbian, Kazakh and other Cyrillic languages, other Latin-script
    languages (German, French, Spanish, Polish, Turkish, ...) and non-Latin
    scripts are reported as "other" and excluded from the main lists.
    """
    text = text or ""
    if not text.strip():
        return "other"
    cyr_chars = re.findall(r"[А-Яа-яЁёІіЇїЄєҐґЎўЈјЉљЊњЋћЂђЏџӘәҒғҚқҢңӨөҰұҮүҺһ]", text)
    lat_chars = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]", text)
    other_script = _OTHER_SCRIPT_RE.findall(text)
    total = len(cyr_chars) + len(lat_chars) + len(other_script)
    if total == 0:
        return "other"
    if other_script and len(other_script) / total >= 0.08:
        return "other"
    if cyr_chars and len(cyr_chars) / total >= 0.20:
        low = text.lower()
        words = re.findall(r"[а-яёіїєґўјљњћђџәғқңөұүһ]+", low)
        if not words:
            return "other"
        # Exclusive vocabulary + language-specific letters. Shared words never
        # count, so a Russian post with a foreign currency (UAH, KZT, ...) stays
        # Russian, while short Ukrainian/Bulgarian/Serbian/Kazakh posts are still
        # recognised as "other".
        scores: dict[str, int] = {"ru": 0, "uk": 0, "bg": 0, "be": 0, "sr": 0, "kk": 0}
        for word in words:
            owner = _CYR_UNIQUE_WORDS.get(word)
            if owner:
                scores[owner] += 2
        scores["ru"] += min(low.count("ы") + low.count("э") + low.count("ё"), 4) * 2
        scores["uk"] += min(low.count("ї") + low.count("є") + low.count("ґ"), 4) * 4 + min(low.count("і"), 2) * 1
        scores["be"] += min(low.count("ў"), 4) * 4
        scores["bg"] += min(len(re.findall(r"[а-я]+ъ\b", low)), 3) * 3
        scores["sr"] += min(sum(low.count(ch) for ch in "јљњћђџ"), 4) * 3
        scores["kk"] += min(sum(low.count(ch) for ch in "әғқңөұүһ"), 4) * 3
        ru_score = scores["ru"]
        other_lang, other_score = max(
            ((lang, scores[lang]) for lang in ("uk", "bg", "be", "sr", "kk")),
            key=lambda item: item[1],
        )
        if ru_score >= other_score and ru_score > 0:
            return "ru"
        if other_score > 0:
            return "other"
        # No vocabulary evidence at all: pure Cyrillic text without any
        # distinctive non-Russian marker is treated as Russian.
        return "ru"
    if lat_chars and len(lat_chars) / total >= 0.55:
        low = text.lower()
        words = re.findall(r"[a-zà-öø-ÿā-ž]+(?:['’][a-z]+)?", low)
        if not words:
            return "other"
        scores = {"en": sum(1 for w in words if w in _EN_PROFILE)}
        for lang, profile in _LATIN_PROFILES.items():
            scores[lang] = sum(1 for w in words if w in profile)
        best_other_lang = max(_LATIN_PROFILES, key=lambda lang: scores[lang])
        en_score = scores["en"]
        other_score = scores[best_other_lang]
        if other_score >= 2 and other_score >= en_score:
            return "other"
        if other_score >= 1 and other_score > en_score:
            return "other"
        non_ascii = sum(1 for ch in low if ord(ch) > 127 and ch.isalpha())
        if non_ascii >= 2:
            return "other"
        if en_score >= 2 and en_score > other_score:
            return "en"
        if en_score >= 1 and other_score == 0 and non_ascii == 0:
            # Short English lead posts like "Need a developer" need a strong
            # domain word or a second English signal; otherwise ambiguous
            # ASCII Latin text (Scandinavian, etc.) is treated as "other".
            strong = {"need", "needed", "looking", "look", "hiring", "hire", "developer", "developers",
                      "freelancer", "website", "project", "budget", "paid", "build", "fix", "parser",
                      "automation", "bot", "help", "want", "seeking", "anyone", "someone", "website",
                      "web", "site", "software", "app", "python", "wordpress", "shopify", "parser"}
            if any(w in strong for w in words) or len(words) <= 3:
                # "Need a developer", "Looking for freelancer", "Paid project"
                if any(w in _EN_PROFILE for w in words):
                    return "en"
        return "other"
    return "other"



def is_supported_language(language: str | None) -> bool:
    return (language or "").lower() in SUPPORTED_LANGUAGES


def stable_hash_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:12], 16)


def tokens(text: str) -> list[str]:
    return [t.lower().replace("ё", "е") for t in _WORD_RE.findall(text or "")]


def simhash64(text: str) -> str:
    """64-bit SimHash encoded as 16 hex characters. Empty text -> empty string."""
    toks = tokens(text)
    if not toks:
        return ""
    # Word unigrams + bigrams provide robustness for short posts.
    features = list(toks) + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    vector = [0] * 64
    for feature in features:
        digest = int(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).hexdigest(), 16)
        for bit in range(64):
            vector[bit] += 1 if (digest >> bit) & 1 else -1
    result = 0
    for bit in range(64):
        if vector[bit] > 0:
            result |= 1 << bit
    return f"{result:016x}"


def hamming_distance(a: str, b: str) -> int:
    if not a or not b or len(a) != len(b):
        return 64
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return 64


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def parse_json_list(value: Any, default: list | None = None) -> list:
    if value is None:
        return list(default or [])
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else list(default or [])
        except (ValueError, TypeError):
            return list(default or [])
    return list(default or [])


def parse_json_dict(value: Any, default: dict | None = None) -> dict:
    if value is None:
        return dict(default or {})
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else dict(default or {})
        except (ValueError, TypeError):
            return dict(default or {})
    return dict(default or {})


def format_budget(
    budget_min: float | None,
    budget_max: float | None,
    currency: str | None,
    *,
    approx: bool = False,
) -> str:
    """Human readable money range without inventing precision."""
    symbols = {"RUB": "₽", "USD": "$", "EUR": "€", "UAH": "₴", "KZT": "₸", "GBP": "£", "PLN": "zł"}
    cur = (currency or "").upper()

    def fmt(value: float) -> str:
        if value >= 1000 and abs(value - round(value)) < 0.01:
            return f"{int(round(value)):,}".replace(",", " ")
        return f"{value:,.2f}".replace(",", " ").rstrip("0").rstrip(".")

    if budget_min is None and budget_max is None:
        return "не указан"
    if cur in symbols:
        sym = symbols[cur]
        if cur == "USD":
            left = f"{sym}{fmt(budget_min)}" if budget_min is not None else "?"
            right = f"{sym}{fmt(budget_max)}" if budget_max is not None else "?"
        else:
            left = f"{fmt(budget_min)} {sym}" if budget_min is not None else "?"
            right = f"{fmt(budget_max)} {sym}" if budget_max is not None else "?"
    else:
        label = cur or "валюта не указана"
        left = f"{fmt(budget_min)} {label}" if budget_min is not None else "?"
        right = f"{fmt(budget_max)} {label}" if budget_max is not None else "?"
    prefix = "≈ " if approx else ""
    if budget_min is not None and budget_max is not None:
        if abs(budget_min - budget_max) < 0.01:
            return f"{prefix}{left}"
        return f"{prefix}{left} – {right}"
    if budget_max is not None:
        return f"{prefix}до {right}"
    return f"{prefix}от {left}"


# Supported budget currencies. Other currencies (EUR, GBP, UAH, KZT, PLN, ...)
# are never converted or shown in the main lists.
SUPPORTED_CURRENCIES: tuple[str, ...] = ("RUB", "USD")


def is_supported_currency(currency: str | None) -> bool:
    return (currency or "").upper() in SUPPORTED_CURRENCIES


def budget_to_rub(budget_min: float | None, budget_max: float | None, currency: str | None) -> float | None:
    """RUB budget amount used ONLY for RUB range filtering/sorting.

    No cross-currency conversion is performed: USD/other currencies return None
    (the original amount and currency stay in budget_min/budget_max/budget_currency).
    The historical column name `budget_rub_estimate` is kept for compatibility.
    """
    amount = budget_max if budget_max is not None else budget_min
    if amount is None:
        return None
    if (currency or "").upper() != "RUB":
        return None
    return round(float(amount), 2)


def score_tier(score: float, is_commercial: bool = True) -> str:  # re-exported convenience
    if not is_commercial:
        return "non_commercial"
    if score >= 90:
        return "very_high"
    if score >= 75:
        return "high"
    if score >= 50:
        return "medium"
    return "low"


def top_terms(text: str, limit: int = 25) -> list[str]:
    """Content words for local feedback learning (no external calls)."""
    stop = {
        "и", "в", "на", "с", "по", "для", "не", "что", "как", "это", "или", "к", "у", "о",
        "а", "но", "из", "за", "от", "до", "же", "бы", "вы", "мы", "я", "он", "она", "они",
        "все", "всё", "если", "то", "так", "уже", "есть", "нужно", "нужен", "нужна", "надо",
        "можно", "ли", "при", "под", "над", "без", "их", "его", "ее", "её", "свой", "свою",
        "the", "a", "an", "and", "or", "for", "to", "of", "in", "on", "with", "is", "are",
        "be", "this", "that", "it", "i", "we", "you", "my", "our", "your", "need", "needed",
        "looking", "look", "want", "wanted", "please", "help", "can", "someone", "anyone",
        "will", "would", "like", "have", "has", "from", "by", "at", "as", "not", "but", "if",
        "me", "am", "was", "were", "they", "them", "their", "there", "here", "about", "into",
    }
    counts: dict[str, int] = {}
    for token in tokens(strip_urls(text)):
        if len(token) < 4 or token in stop or token.isdigit():
            continue
        counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [word for word, _ in ranked[:limit]]


def merge_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()
