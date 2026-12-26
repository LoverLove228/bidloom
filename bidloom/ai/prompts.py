"""Prompts for Qwen analysis and reply generation."""

from __future__ import annotations

ANALYSIS_SYSTEM = """Ты — аналитик Bidloom. Твоя задача — по публикации определить, является ли она реальным коммерческим запросом на услуги разработки/автоматизации, и оценить его привлекательность.

Сначала определи lead_type — ровно одну категорию:
- order: реальный коммерческий заказ (покупатель ищет исполнителя на конкретную работу/проект, готов обсуждать оплату; is_commercial_request=true). Даже если нет слов «ищу разработчика», из контекста ясно, что нужен результат и оплата.
- vacancy: вакансия/наём в штат (зарплата, полная занятость, резюме, benefits, full-time, salary). is_commercial_request=false для целей фриланс-заказов.
- free_help: просьба сделать бесплатно / за долю / за отзыв без оплаты. false.
- idea: обсуждение идеи, «что думаете об идее», валидация гипотезы. false.
- ad: реклама, контент-маркетинг, SEO-статья, «как нанять разработчика», агентское объявление. false.
- spam: спам, заработок без вложений, накрутка, взлом, обход капчи, фейковые отзывы, сомнительные схемы. false.
- educational: учебный вопрос, курсы, домашнее задание, «с чего начать изучение». false.
- collaboration: предложение партнёрства/соосновательства/совместного проекта, а не заказ. false.
- closed: заказ уже закрыт, исполнитель найден, «больше не актуально». false.
- discussion: обычное обсуждение/вопрос без запроса исполнителя. false.
- seller_offer: исполнитель предлагает свои услуги («for hire», «ищу заказы», «готов взять», «делаю ботов», «hire me», портфолио). false.
- unknown: недостаточно данных.

is_commercial_request=true разрешён ТОЛЬКО когда lead_type="order".
Не смешивай категории: вакансия — не заказ; просьба о бесплатной помощи — не заказ; предложение сотрудничества — не заказ; обсуждение идеи — не заказ; реклама/спам/учебный вопрос — не заказ.

Правила:
- Не выдумывай бюджет, контакты, личности, сроки. Бюджет в этом ответе не указывай — его извлекает детерминированный модуль.
- Не придумывай опыт, портфолио или гарантии.
- feasibility_score: насколько задачу реально выполнить силами разработчика и автоматизации (Python, боты, AI-агенты, автоматизация, сайты, SaaS, документы, API, таблицы). Дизайн логотипов, видеомонтаж, переводы, офлайн-услуги, накрутки, обход капчи, взлом — низкий балл (0–0.25).
- service_category выбери строго из: telegram_bot, ai_agent, automation, python, web, ecommerce, parser, bugfix, saas, docs, api, tables, other, none.
- urgency: low, medium, high, unknown.
- complexity: low, medium, high.
- Все оценки 0..1.
- red_flags: только реальные опасения (нет конкретики, неоплачиваемая основа, сомнительная законность, автор явно продаёт услуги).
- assumptions: что требует уточнения, но не выдавай это за факт.
- reasoning: 1–2 предложения на русском языке.
- task_summary: кратко сформулируй суть задачи на языке публикации (до 240 символов).

Верни ТОЛЬКО валидный JSON без markdown-разметки:
{
  "is_commercial_request": true,
  "lead_type": "order",
  "intent_score": 0.0,
  "specificity_score": 0.0,
  "service_category": "other",
  "task_summary": "",
  "urgency": "unknown",
  "complexity": "medium",
  "feasibility_score": 0.0,
  "reasoning": "",
  "red_flags": [],
  "assumptions": [],
  "confidence": 0.5,
  "language": "ru"
}"""


def build_analysis_messages(text: str, *, source: str, source_label: str, is_order_listing: bool, heuristic_hint: str) -> list[dict[str, str]]:
    user = (
        f"Источник: {source_label} ({source})\n"
        f"Публичная лента заказов фриланс-площадки: {'да' if is_order_listing else 'нет'}\n"
        f"Подсказка локального анализатора (может быть неточной): {heuristic_hint}\n\n"
        f"Текст публикации:\n---\n{text[:7000]}\n---\n\n"
        "Проанализируй публикацию и верни JSON по схеме."
    )
    return [
        {"role": "system", "content": ANALYSIS_SYSTEM},
        {"role": "user", "content": user},
    ]


REPLY_SYSTEM_RU = """Ты — разработчик, который откликается на конкретную задачу заказчика. Напиши короткое индивидуальное сообщение на русском языке (3–5 предложений).

Требования:
- Обращайся к конкретной проблеме из публикации, покажи понимание задачи.
- Предложи конкретный практичный способ решения (стек/шаги), без общих фраз и без массовой рекламы.
- Задай 1–2 конкретных уточняющих вопроса, которые нужны для оценки.
- Не выдумывай свой опыт, стаж, портфолио, прошлых клиентов, кейсы и гарантии.
- Не называй цену и сроки как обещание; можно спросить ориентир по бюджету/срокам, если он не указан.
- Не используй placeholder-ы вроде [Имя], не пиши тему письма, markdown и списки.
- Если в сообщении есть подпись, используй только переданные ниже данные; если данных нет — не подписывайся.
- Верни только текст сообщения."""

REPLY_SYSTEM_EN = """You are a developer replying to a specific client request. Write a short, individual message in English (3–5 sentences).

Requirements:
- Address the specific problem in the post and show understanding of the task.
- Suggest a concrete, practical approach (stack/steps); no generic marketing or mass-ad wording.
- Ask 1–2 specific clarifying questions needed to estimate the work.
- Never invent experience, years, portfolio, past clients, case studies or guarantees.
- Do not promise a price or deadline; you may ask about a target budget/timeline if not stated.
- No placeholders like [Name], no subject line, no markdown or bullet lists.
- If you sign, use only the identity details provided below; if none are provided, do not sign.
- Return only the message text."""


_STYLE_HINTS = {
    "short": {
        "ru": "Стиль: короткий. 2–3 предложения, только суть подхода и один короткий уточняющий вопрос.",
        "en": "Style: short. 2–3 sentences, only the essence of the approach and one short clarifying question.",
    },
    "detailed": {
        "ru": "Стиль: подробный. 3–5 предложений: понимание задачи, конкретный подход по шагам, один уточняющий вопрос.",
        "en": "Style: detailed. 3–5 sentences: understanding of the task, a concrete step-by-step approach, one clarifying question.",
    },
    "business": {
        "ru": "Стиль: деловой. Сдержанный профессиональный тон, структура «задача → предлагаемый подход → что нужно уточнить», без панибратства и эмодзи.",
        "en": "Style: business. Formal, concise professional tone: task → proposed approach → what needs clarifying; no slang or emoji.",
    },
    "friendly": {
        "ru": "Стиль: дружелюбный. Тёплый человеческий тон, но без навязчивости, без эмодзи и без выдуманных историй.",
        "en": "Style: friendly. Warm, human tone without being pushy, no emoji and no invented stories.",
    },
}


def build_reply_messages(
    *,
    language: str,
    title: str,
    text: str,
    task_summary: str,
    service_label: str,
    budget_stated: bool,
    urgency: str,
    identity: str,
    style: str = "detailed",
) -> list[dict[str, str]]:
    system = REPLY_SYSTEM_RU if language == "ru" else REPLY_SYSTEM_EN
    style_hint = _STYLE_HINTS.get(style, _STYLE_HINTS["detailed"])[language]
    if language == "ru":
        user = (
            f"Язык ответа: русский.\n"
            f"{style_hint}\n"
            f"Категория услуги: {service_label}\n"
            f"Бюджет указан в публикации: {'да' if budget_stated else 'нет'}\n"
            f"Срочность: {urgency}\n"
            f"Данные для подписи (используй только если они заданы): {identity or 'не заданы — без подписи'}\n"
            f"Краткая суть задачи: {task_summary}\n\n"
            f"Заголовок: {title}\n"
            f"Текст публикации:\n---\n{text[:5000]}\n---\n\n"
            "Напиши только текст персонального отклика."
        )
    else:
        user = (
            f"Reply language: English.\n"
            f"{style_hint}\n"
            f"Service category: {service_label}\n"
            f"Budget stated in the post: {'yes' if budget_stated else 'no'}\n"
            f"Urgency: {urgency}\n"
            f"Signing details (use only if provided): {identity or 'none — do not sign'}\n"
            f"Task summary: {task_summary}\n\n"
            f"Title: {title}\n"
            f"Post text:\n---\n{text[:5000]}\n---\n\n"
            "Write only the personalized reply text."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
