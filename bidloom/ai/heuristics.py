"""Deterministic NLP layer: buyer intent, budget, urgency, fit, classification.

The heuristic analyzer always runs locally and never needs an API key.
It is intentionally transparent: every decision can be explained by regex
signals and is covered by tests. Qwen (when enabled) refines the result.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable

from ..models import (
    LEAD_TYPE_LABELS,
    SERVICE_LABELS,
    BudgetInfo,
    Complexity,
    ContactInfo,
    LeadAnalysis,
    LeadType,
    RawPost,
    RevenueEstimate,
    ServiceCategory,
    Urgency,
)
from ..contact_policy import evaluate_contact
from ..utils import detect_language, is_supported_currency, normalize_text, squeeze, strip_urls, truncate
from .geo import detect_country


def _compile(patterns: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE | re.UNICODE) for p in patterns]


def _matches(patterns: list[re.Pattern[str]], text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for match in pattern.finditer(text):
            value = match.group(0).strip()
            key = squeeze(value)
            if key and key not in seen:
                seen.add(key)
                found.append(value)
    return found


# --------------------------------------------------------------------------
# Intent patterns
# --------------------------------------------------------------------------

RU_BUYER_STRONG = _compile(
    [
        r"(?<!\w)ищу\s+(?:исполнител\w*|разработчик\w*|программист\w*|специалист\w*|фрилансер\w*|подрядчик\w*|команд\w*|студи\w*|агентств\w*|человека|того,?\s*кто|мастера|специалиста)",
        r"(?<!\w)ищем\s+(?:исполнител\w*|разработчик\w*|программист\w*|специалист\w*|фрилансер\w*|подрядчик\w*|человека|того,?\s*кто|команд\w*)",
        r"(?<!\w)нужен\s+(?:срочно\s+)?(?:хороший\s+|опытный\s+|толковый\s+|профессиональный\s+)?(?:разработчик\w*|программист\w*|исполнител\w*|специалист\w*|фрилансер\w*|подрядчик\w*|человек\w*|мастер\w*|бот\w*|телеграм\w*|tg\s*бот\w*|сайт\w*|лендинг\w*|скрипт\w*|парсер\w*|интегратор\w*|автоматизатор\w*|api|python|питон|модул\w*|плагин\w*|макрос\w*|сервис\w*|инструмент\w*)",
        r"(?<!\w)нужен\s+(?:[\w-]+\s+){0,2}(?:бот\w*|сайт\w*|скрипт\w*|парсер\w*|парсинг\w*|автоматизаци\w*|интеграци\w*|нейросет\w*|интернет[\s-]?магазин\w*|модул\w*|плагин\w*|макрос\w*|сервис\w*|инструмент\w*|специалист\w*|разработчик\w*)",
        r"(?<!\w)нужен\s+(?:срочно\s+)?(?:[\w-]+\s+){0,3}(?:telegram|tg|телеграм\w*|тг)[\s-]*(?:бот\w*|bot\w*)",
        r"(?<!\w)нужен\s+(?:срочно\s+)?(?:[\w-]+\s+){0,3}(?:чат[\s-]?бот\w*|discord[\s-]?бот\w*|whatsapp[\s-]?бот\w*|ии[\s-]?агент\w*|ai[\s-]?агент\w*|веб[\s-]?приложен\w*|web\s*app\w*|mvp\b|saas\b)",
        r"(?<!\w)нужна\s+(?:[\w-]+\s+){0,2}(?:автоматизаци\w*|интеграци\w*|доработк\w*|разработк\w*|настройк\w*|поддержк\w*)",
        r"(?<!\w)нужна\s+(?:срочно\s+)?(?:автоматизаци\w*|программ\w*|интеграци\w*|доработк\w*|помощь\w*|разработк\w*|систем\w*|таблиц\w*|обработк\w*|нейросет\w*|ии[\s-]?агент\w*|поддержк\w*|настройк\w*)",
        r"(?<!\w)нужно\s+(?:срочно\s+)?(?:сделать|доработать|написать|разработать|автоматизировать|настроить|исправить|прикрутить|интегрировать|распарсить|перенести|создать|реализовать|собрать|запрограммировать|подключить|выгрузить|рассчитать|оценить|переделать|улучшить|доделать)",
        r"(?<!\w)нужны\s+(?:специалист\w*|разработчик\w*|исполнител\w*|услуги|руки)",
        r"(?<!\w)требу(?:ется|ются)\s+(?:срочно\s+)?(?:[\w-]+\s+){0,2}(?:разработчик\w*|программист\w*|исполнител\w*|специалист\w*|фрилансер\w*|подрядчик\w*|человек\w*|бот\w*|телеграм\w*|сайт\w*|скрипт\w*|парсер\w*|программ\w*|автоматизаци\w*|интеграци\w*|доработк\w*|настройк\w*|помощь\w*|разработк\w*|создани\w*|написани\w*|исправлени\w*|сделать|написать|разработать|настроить|исправить|реализовать|создать|собрать|подключить|перенести|обработать)",
        r"(?<!\w)нужн[аы]?\s+(?:[\w-]+\s+){0,2}(?:команд\w*|студи\w*|агентств\w*)\b",
        r"(?<!\w)кто\s+(?:может|сможет|умеет|занимается|делает|пишет|разрабатывает|возьм[её]тся|возьмется|готов|умеет делать)\b",
        r"(?<!\w)(?:может|сможет)\s+кто(?:-нибудь|-то)?\s+(?:сделать|помочь|разработать|написать|настроить|собрать|реализовать|интегрировать|автоматизировать|подсказать|подключить|починить|исправить)",
        r"(?<!\w)(?:посоветуйте|порекомендуйте|подскажите),?\s+(?:пожалуйста,?\s+)?(?:хорошего\s+|толкового\s+|опытного\s+|нормального\s+)?(?:разработчик\w*|программист\w*|исполнител\w*|специалист\w*|фрилансер\w*|подрядчик\w*|команд\w*|студи\w*|того,?\s*кто|кто\s+(?:может|занимается|делает))",
        r"(?<!\w)(?:подскажите|порекомендуйте),?\s+кто\s+(?:может|занимается|делает|умеет)",
        r"(?<!\w)готов(?:ы)?\s+(?:заплатить|оплатить|платить|выделить\s+бюджет|заплатить\s+за)",
        r"(?<!\w)(?:оплачу|оплатим|заплачу|заплатим)\s+(?:работу|разработку|заказ|задачу|труд|время|по\s+факту|сразу|по\s+договор[её]нности)",
        r"(?<!\w)(?:за\s+оплату|на\s+платной\s+основе|платная\s+(?:задача|работа|разработка|услуга)|оплачиваемая\s+(?:задача|работа|разработка|услуга)|с\s+оплатой|по\s+договорной\s+цене)",
        r"(?<!\w)интересует\s+(?:разработка|создание|автоматизация|бот\w*|сайт\w*|скрипт\w*|интеграци\w*|услуги|специалист\w*|разработчик\w*|доработка|настройка|внедрение)",
        r"(?<!\w)(?:нанять|найму|нанимаем|нанимаю)\s+(?:[\w-]+\s+){0,2}(?:разработчик\w*|программист\w*|исполнител\w*|специалист\w*|фрилансер\w*|подрядчик\w*|человек\w*|команд\w*|бот\w*|агентств\w*)",
        r"(?<!\w)заказать\s+(?:разработку|создание|бота|бот|сайт|лендинг|скрипт|парсер|автоматизацию|интеграцию|настройку|доработку|программу|приложение|услугу)",
        r"(?<!\w)(?:сколько\s+(?:будет\s+)?стоить|сколько\s+стоит\s+(?:разработка|создание|бот|сайт|скрипт|автоматизация|интеграция|услуга|работа)|какова\s+стоимость|рассчитайте\s+стоимость|нужен\s+расч[её]т\s+стоимости|смета\s+на\s+(?:разработку|создание|проект|работы))",
        r"(?<!\w)(?:есть|появилась|появился)\s+(?:задача|заказ|проект)\s*(?:[:—-]|на\s+(?:разработку|создание|автоматизацию|бот|сайт|скрипт|интеграцию))",
        r"(?<!\w)(?:есть|появилась|появился)\s+(?:срочн\w+\s+|новая\s+|интересная\s+|оплачиваемая\s+|платная\s+|небольшая\s+|небольшой\s+)?(?:задача|заказ|проект)\b",
        r"(?<!\w)есть\s+(?:бюджет|оплата|финансирование|бюджет\s+на\s+(?:разработку|проект|сайт|бота|автоматизацию))\b",
        r"(?<!\w)бюджет\s+(?:на\s+разработку|на\s+проект|на\s+сайт|на\s+бота|на\s+автоматизацию|есть|выделен)\b",
        r"(?<!\w)(?:ищу|ищем|нужен|нужна|требуется)\s+(?:срочно\s+)?(?:подрядчик\w*|фрилансер\w*|исполнител\w*|разработчик\w*|программист\w*|специалист\w*)\b",
        r"(?<!\w)(?:готов|готова|готовы)\s+(?:заплатить|оплатить)\s+(?:за\s+работу|за\s+проект|за\s+задачу|за\s+разработку|по\s+договору)?",
        r"(?<!\w)(?:ищу|ищем)\s+(?:информацию|решение|инструмент|сервис|программу|бота|сайт)\b",
    ]
)

EN_BUYER_STRONG = _compile(
    [
        r"(?<!\w)(?:i(?:'m| am)|we(?:'re| are))?\s*(?:looking|searching)\s+for\s+(?:a\s+|an\s+|some\s+)?(?:[\w.+#-]+\s+){0,3}(?:developer|programmer|freelancer|engineer|contractor|specialist|expert|dev|team|agency|someone|somebody|person|consultant)\b",
        r"(?<!\w)(?:looking|searching)\s+for\s+(?:someone|somebody)\s+(?:to|who\s+can)\b",
        r"(?:(?:i|we)\s+(?:really\s+|urgently\s+|currently\s+)?(?:need|want|would\s+like)|(?:i|we)(?:'re|\s+are)\s+(?:looking\s+to\s+hire|seeking|hiring)|(?:^|[.!?\n])\s*(?:need|seeking|hiring|want|looking\s+to\s+hire))\s+(?:a\s+|an\s+|some\s+)?(?:[\w.+#-]+\s+){0,3}(?:developer|programmer|freelancer|engineer|contractor|specialist|expert|dev|someone|somebody|team|agency|consultant)\b",
        r"(?:(?:i|we)\s+(?:need|want|would\s+like)|(?:^|[.!?\n])\s*(?:need|want))\s+(?:a\s+|an\s+|some\s+|help\s+(?:to|with)\s+)?(?:telegram\s+bot|tg\s+bot|discord\s+bot|bot|python\s+script|script|parser|scraper|website|web\s+app|webapp|landing\s+page|online\s+store|online\s+shop|e-?commerce\s+(?:website|store)|automation|integration|api\s+integration|saas|mvp|dashboard|tool|program|software|app|application|database|workflow|internal\s+tool)\b",
        r"(?<!\w)(?:fix|debug|repair)\s+(?:a\s+|an\s+|my\s+|the\s+|this\s+)?(?:bug|error|issue|website|site|bot|script|app|code)\b",
        r"(?<!\w)(?:i|we)\s+(?:want|would\s+like|need)\s+to\s+(?:hire|build|develop|create|order|fix|automate|integrate|redesign|migrate)\b",
        r"(?<!\w)(?:need|want)\s+(?:someone|somebody|a\s+freelancer|a\s+developer|a\s+programmer|an?\s+expert)\s+to\s+(?:build|develop|create|make|fix|implement|automate|integrate|design|scrape|parse|write|set\s+up)\b",
        r"(?<!\w)(?:looking\s+to\s+hire|want\s+to\s+hire|ready\s+to\s+hire|planning\s+to\s+hire)\b",
        r"(?<!\w)budget\s+(?:is\s+)?available\b",
        r"(?<!\w)(?:i|we)\s+(?:have|got)\s+(?:an?\s+)?(?:budget|funds)\s+(?:available|ready|for|to)\b",
        r"(?:(?:i|we)\s+(?:need|want)|(?:^|[.!?\n])\s*need)\s+(?:help|someone)\s+(?:to|with|building|developing|creating|automating|integrating|fixing|scraping|setting\s+up|migrating)\b",
        r"(?<!\w)(?:can|could)\s+(?:someone|anyone|somebody)\s+(?:recommend|suggest|build|make|help|develop|create|fix|integrate|automate|point\s+me\s+to)\b",
        r"(?<!\w)(?:who|anyone)\s+(?:can|could|knows\s+how\s+to|here\s+to)\s+(?:build|make|develop|help|integrate|automate|create|fix)\b",
        r"(?<!\w)who\s+can\s+(?:build|make|develop|help|integrate|automate|create|fix)\b",
        r"(?<!\w)(?:i(?:'m|\s+am)?|we(?:'re|\s+are)?)\s+(?:willing|happy|ready|able|glad)\s+to\s+pay\b",
        r"(?<!\w)(?:willing|happy|ready|able|glad)\s+to\s+pay\s+(?:up\s+to\s+)?(?:[$€£₽₴₸]\s*\d|\d+\s*(?:usd|eur|gbp|dollars?|k\b))",
        r"(?<!\w)(?:i|we)\s+(?:will|'ll|would|could|can)\s+pay\s+(?:up\s+to\s+)?(?:[$€£₽₴₸]\s*\d|\d+\s*(?:usd|eur|gbp|dollars?|k\b))",
        r"(?<!\w)(?:i|we)\s+(?:will|'ll|would|could|can)\s+pay\s+for\s+(?:a\s+|an\s+|the\s+|this\s+|your\s+|someone\s+|some\s+)?(?:bot|script|website|site|app|application|automation|integration|api|developer|freelancer|programmer|someone|help|work|task|project|service)\b",
        r"(?<!\w)(?:paid\s+(?:gig|project|work|task|opportunity|job)|for\s+pay|compensat(?:e|ed|ion)|fair\s+rate|market\s+rate)\b",
        r"(?<!\w)(?:i|we)\s+(?:have|got|with)\s+(?:a\s+|some\s+)?budget\s+(?:of|to|for|around|up\s+to)\b",
        r"(?<!\w)(?:my|our|the)\s+budget\s+(?:is|of|starts|around|up\s+to|:)",
        r"(?<!\w)budget\s*(?:is|of|:|around|up\s+to|from)\s*[$€£]?\s*\d",
        r"(?<!\w)how\s+much\s+(?:would|will|do|to|for|should)\b",
        r"(?<!\w)(?:get|provide|share|send|need)\s+(?:me\s+)?(?:a\s+)?(?:quote|estimate|proposal)\b",
        r"(?<!\w)(?:request\s+for\s+proposal|\brfp\b|take\s+my\s+money|shut\s+up\s+and\s+take\s+my\s+money)\b",
        r"(?<!\w)commission\s+(?:a|an|someone|this|me)\b",
        r"(?<!\w)(?:dm|message|contact|email)\s+me\s+if\s+you\s+(?:can|could|are\s+able|know\s+how)\b",
        r"(?<!\w)hiring\s*[:\-—]\s*(?:a\s+|an\s+)?(?:developer|programmer|freelancer|engineer|python|web|full[- ]stack|telegram|bot|automation|ai)\b",
        r"(?:^|[.!?\n])\s*(?:we(?:'re|\s+are)\s+hiring|i(?:'m|\s+am)\s+hiring|hiring)\s+(?:a\s+|an\s+)?(?:[\w.+#-]+\s+){0,2}(?:developer|programmer|freelancer|engineer|specialist|expert|dev|someone|team|agency)\b",
        r"(?<!\w)(?:i|we)\s+(?:have|got)\s+(?:a\s+|some\s+)?budget\b",
        r"(?<!\w)(?:bounty|bounty\s+of|bounty\s+for)\s*(?:[:$\d]|for\s+(?:this|the|a|an|implementing|fixing|adding))",
    ]
)

RU_BUYER_MEDIUM = _compile(
    [
        r"(?<!\w)(?:подскажите|посоветуйте|порекомендуйте|помогите|нужна\s+помощь|нужен\s+совет)\b",
        r"(?<!\w)(?:есть|появилась)\s+(?:задача|идея|проект|потребность|запрос)\b",
        r"(?<!\w)хоч(?:у|им)\s+(?:автоматизировать|сделать|создать|заказать|разработать|написать|внедрить|упростить|улучшить|переделать|настроить)\b",
        r"(?<!\w)планиру(?:ю|ем)\s+(?:сделать|разработать|автоматизировать|внедрить|заказать|создать|запустить)\b",
        r"(?<!\w)(?:надо|нужно|необходимо)\b",
        r"(?<!\w)как\s+(?:лучше|правильно|можно|автоматизировать|сделать|реализовать|интегрировать|организовать|настроить)\b",
        r"(?<!\w)может\s+кто\b",
        r"(?<!\w)кто-нибудь\s+(?:знает|пользовался|может|делал|сталкивался)\b",
        r"(?<!\w)(?:ищу|ищем)\s+(?:информацию|решение|инструмент|сервис|программу|бота|сайт|подход|вариант)\b",
        r"(?<!\w)интересует\s+(?:тема|вопрос|опыт|мнение|возможность|вариант)\b",
        r"(?<!\w)(?:нужен|нужна|нужно)\b",
        r"(?<!\w)посоветуйте\b",
        r"(?<!\w)(?:где|у\s+кого)\s+(?:можно\s+)?(?:заказать|найти\s+(?:разработчика|специалиста|исполнителя)|сделать)\b",
        r"(?<!\w)вакансия\b",
    ]
)

EN_BUYER_MEDIUM = _compile(
    [
        r"(?<!\w)(?:looking|searching)\s+for\b",
        r"(?<!\w)(?:i|we)\s+(?:need|want)\b",
        r"(?<!\w)(?:need|want)\s+(?:help|advice|recommendations?|suggestions?|input|opinions?)\b",
        r"(?<!\w)(?:how|what)\s+(?:can|should|do|would)\s+(?:i|we|you)\b",
        r"(?<!\w)how\s+to\b",
        r"(?<!\w)(?:is\s+there|are\s+there|any)\s+(?:a\s+|an\s+)?(?:tool|app|service|software|platform|library|way)\b",
        r"(?<!\w)(?:can|could)\s+(?:someone|anyone|somebody)\s+(?:recommend|suggest|explain|help|point)\b",
        r"(?<!\w)(?:recommendations?|suggestions?|advice|thoughts|opinions?)\s*(?:\?|on|for|about|welcome)",
        r"(?<!\w)(?:i'?m|we'?re|i\s+am|we\s+are)\s+(?:looking|searching|trying)\b",
        r"(?<!\w)(?:help\s+(?:me|us)\s+(?:to|with|build|make|automate|integrate|choose))\b",
        r"(?<!\w)(?:is|are)\s+you\s+(?:a\s+|an\s+)?(?:developer|programmer|freelancer)\b",
        r"(?<!\w)hiring\b",
        r"(?<!\w)who\s+else\b",
    ]
)

# Explicit "I sell services" signals. These veto commercial-buyer status.
RU_SELLER_HARD = _compile(
    [
        r"(?<!\w)ищу\s+(?:работу|заказы|заказ|подработку|проекты|проект|клиентов|постоянную\s+работу|удал[её]нную\s+работу|новые\s+заказы|заказы\s+на)\b",
        r"(?<!\w)(?:предлагаю|оказываю)\s+(?:свои\s+)?услуги\b",
        r"(?<!\w)(?:мои|наши)\s+услуги\b",
        r"(?<!\w)(?:возьму|возьм[её]м)\s+(?:ваш\s+)?(?:заказ|проект|задачу|работу)\b",
        r"(?<!\w)(?:готов|готова|готовы)\s+(?:взять|выполнить|взяться)\b",
        r"(?<!\w)выполню\s+(?:ваш\s+)?(?:заказ|задачу|проект|работу)\b",
        r"(?<!\w)(?:сделаю|напишу|разработаю|соберу)\s+(?:вам\s+|под\s+ключ\s+)?(?:бота|бот|сайт|лендинг|скрипт|парсер|программу|приложение|телеграм-бота|телеграм\s+бота|автоматизацию|интеграцию|модуль|плагин)\b",
        r"(?<!\w)(?:сделаю|напишу|разработаю|соберу)\s+(?:под\s+ключ|на\s+заказ)\b",
        r"(?<!\w)(?:свободен|свободна|открыт[а]?)\s+(?:для|к)\s+(?:новым\s+)?(?:заказам|проектам|сотрудничеству|работе)\b",
        r"(?<!\w)есть\s+(?:свободные\s+)?(?:окна|места|часы)\s+(?:для|на)\b",
        r"(?<!\w)(?:мы|я)\s*[-—–]?\s*(?:команда|агентство|студия)\s+(?:разработки|дизайна|маркетинга|автоматизации)\b",
        r"(?<!\w)предлагаю\s+(?:разработку|создание|услуги|сотрудничество)\b",
        r"(?<!\w)(?:напишу|сделаю|разработаю)\s+(?:телеграм|tg|python|веб|wordpress)?\s*-?(?:бот|сайт|скрипт)\s+(?:недорого|под\s+ключ|качественно|быстро)\b",
    ]
)

EN_SELLER_HARD = _compile(
    [
        r"\[for\s*hire\]|\(for\s*hire\)|\[forhire\]|\[fh\]",
        r"(?<!\w)available\s+for\s+(?:work|hire|freelance|projects|new\s+projects|contract)\b",
        r"(?<!\w)hire\s+me\b",
        r"(?<!\w)(?:my|our)\s+services\b",
        r"(?<!\w)(?:i|we)\s+(?:offer|provide)\s+(?:web|mobile|software|development|automation|design|freelance|my|our|professional|affordable|reliable|full[- ]stack|python|bot)\b",
        r"(?<!\w)(?:dm|message|contact|email)\s+me\s+(?:if\s+you\s+need|for\s+(?:your|any|all)|to\s+discuss\s+your)\b",
        r"(?<!\w)(?:i|we)\s+(?:can|will|could)\s+(?:build|make|develop|create|design|write|automate|integrate|fix)\s+(?:you\s+|your\s+)?(?:a\s+|an\s+|the\s+)?(?:bot|website|site|app|application|script|tool|saas|mvp|solution|project|system|automation|integration|telegram\s+bot|python\s+script|web\s+app)\b",
        r"(?<!\w)(?:i|we)\s+(?:build|develop|create|make)\s+(?:custom\s+)?(?:bots|telegram\s+bots|websites|web\s+apps|scripts|tools|saas|mvps|automations|applications)\s+(?:for|that)\b",
        r"(?<!\w)accepting\s+new\s+(?:projects|clients|work)\b",
        r"(?<!\w)(?:open|available)\s+to\s+(?:new\s+)?(?:projects|opportunities|work|clients)\b",
        r"(?<!\w)seeking\s+work\b",
        r"(?<!\w)(?:my|our)\s+rates?\s*(?::|are|start|starting)\b",
        r"(?<!\w)rates?\s*:\s*(?:starting\s+from|from)?\s*[$€£]\s*\d",
        r"(?<!\w)payment\s*:\s*(?:crypto|bitcoin|usdt|bank\s+transfer|paypal|wise)\b",
        r"(?<!\w)open\s+for\s+(?:freelance|contract|work|projects)\b",
    ]
)

RU_SELLER_SOFT = _compile(
    [
        r"(?<!\w)я\s*[-—–]?\s*(?:python|питон|веб|php|js|wordpress|битрикс|telegram|web|full[- ]stack)?\s*-?(?:разработчик|программист|фрилансер|специалист|инженер|дизайнер|копирайтер|маркетолог)\b",
        r"(?<!\w)(?:занимаюсь|занимаемся)\s+(?:разработкой|созданием|автоматизацией|написанием|версткой|дизайном)\b",
        r"(?<!\w)(?:делаю|пишу|разрабатываю|создаю)\s+(?:ботов|боты|сайты|скрипты|телеграм-ботов|телеграм\s+ботов|парсеры|приложения|автоматизацию)\b",
        r"(?<!\w)(?:пишите|обращайтесь|стучитесь)\s+(?:в\s+)?(?:лс|личку|личные\s+сообщения|телеграм|тг|telegram|whatsapp)\b",
        r"(?<!\w)пиши\s+в\s+(?:лс|личку)\b",
        r"(?<!\w)(?:мои|наши)\s+(?:работы|кейсы|проекты|портфолио)\b",
        r"(?<!\w)портфолио\b",
        r"(?<!\w)(?:опыт\s+работы|стаж\s+работы)\b",
        r"(?<!\w)под\s+ключ\b",
        r"(?<!\w)недорого\b",
        r"(?<!\w)(?:качественно|быстро|в\s+срок)\s+(?:и\s+недорого|выполню|сделаю)",
        r"(?<!\w)фрилансер\b",
    ]
)

EN_SELLER_SOFT = _compile(
    [
        r"(?<!\w)(?:i(?:'m| am)|we(?:'re| are))\s+(?:a\s+|an\s+)?(?:freelance\s+|senior\s+|full[- ]stack\s+|python\s+|web\s+|ai\s+|software\s+)?(?:developer|programmer|designer|engineer|copywriter|freelancer)\b",
        r"(?<!\w)(?:i|we)\s+specialize\s+in\b",
        r"(?<!\w)check\s+out\s+my\s+(?:portfolio|website|work|github)\b",
        r"(?<!\w)(?:years?\s+of\s+experience|\d+\+?\s+years?\s+(?:of\s+)?experience)\b",
        r"(?<!\w)my\s+portfolio\b",
        r"(?<!\w)(?:i|we)\s+build\b",
        r"(?<!\w)turnkey\b",
    ]
)

# Sentence-initial "Willing to pay..." (often a title) is a buyer signal.
EN_WILLING_START = _compile(
    [
        r"(?:^|[.!?\n])\s*(?:willing|happy|ready|glad)\s+to\s+pay\b",
    ]
)

# Content marketing, SEO articles, agency ads and rhetorical "has anyone hired"
# posts. They are not buyers even if they contain hiring vocabulary.
NON_BUYER_HARD = _compile(
    [
        r"(?<!\w)как\s+(?:нанять|выбрать|найти)\s+(?:разработчик\w*|программист\w*|фрилансер\w*|подрядчик\w*|команд\w*|студи\w*)",
        r"(?<!\w)почему\s+стоит\s+нанять\b",
        r"(?<!\w)(?:полное|подробное|краткое|пошаговое)\s+руководство\b",
        r"(?<!\w)топ[\s-]*\d+\s+причин\b",
        r"(?<!\w)на\s+что\s+обратить\s+внимание\s+при\s+выборе\b",
        r"(?<!\w)какие\s+навыки\s+должен\s+иметь\b",
        r"(?<!\w)(?:читайте\s+далее|подробнее\s+на\s+сайте|перейти\s+на\s+сайт|оставьте\s+заявку)\b",
        r"(?<!\w)(?:кто-нибудь|кто-то)\s+(?:уже\s+)?(?:нанимал|пользовался|пробовал|заказывал)\b",
        r"(?<!\w)(?:подборка|рейтинг)\s+(?:фрилансеров|разработчиков|студий|сервисов|подрядчиков)\b",
        r"(?<!\w)(?:мы|наша\s+компания|наше\s+агентство)\s+(?:предлагаем|оказываем|поможем|предоставляем)\b",
        r"(?<!\w)закажите\s+(?:разработку|сайт|бота|приложение)\s+у\s+нас\b",
        r"(?<!\w)how\s+to\s+(?:hire|choose|find|pick|select)\b",
        r"(?<!\w)why\s+(?:hire|choose|you\s+should\s+hire)\b",
        r"\b(?:definitive|complete|ultimate|detailed|comprehensive)\s+guide\b",
        r"\b(?:guide|checklist)\s+(?:on|to|for)\s+(?:hiring|choosing|finding|selecting)\b",
        r"\btop\s+\d+\s+(?:reasons|ways|tips)\b",
        r"(?<!\w)what\s+should\s+(?:i|you)\s+look\s+for\s+when\s+hiring\b",
        r"(?<!\w)what\s+(?:skills|qualities)\b[^\n]{0,90}\b(?:hiring|hire|choosing)\b",
        r"(?<!\w)when\s+hiring\s+(?:a|an)\b",
        r"(?<!\w)has\s+anyone\s+(?:hired|used|tried|worked\s+with|recommend)\b",
        r"(?<!\w)(?:recommendations?|tips|advice)\s+(?:on|for|and)\s+(?:hiring|finding|choosing|a\s+reliable)\b",
        r"(?<!\w)read\s+more\b",
        r"(?<!\w)(?:we|our\s+(?:company|agency|team))\s+(?:offer|offers|provide|provides|help\s+you|specialize|specializes)\b",
        r"(?<!\w)offers?\s+(?:top[- ]notch|professional|expert|certified|dedicated|affordable|reliable|comprehensive)\b",
        r"(?<!\w)(?:looking\s+for|need)\s+(?:a|an)\s+[\w-]+\s+developer\s+in\s+[^?\n]{1,40}\?\s*(?:get|hire|contact|build)\b",
        r"(?<!\w)(?:get|build)\s+(?:a|your)\s+(?:website|web\s+app|app|project)\s+built\s+for\s+your\s+business\b",
        r"(?<!\w)(?:contact\s+us|request\s+a\s+quote\s+today|book\s+a\s+free\s+consultation)\b",
    ]
)

DISCUSSION_PATTERNS = _compile(
    [
        r"(?<!\w)что\s+вы\s+думаете\b",
        r"(?<!\w)как\s+вы\s+думаете\b",
        r"(?<!\w)ваше\s+мнение\b",
        r"(?<!\w)кто\s+(?:использует|пробовал|тестировал|пользуется)\b",
        r"(?<!\w)поделитесь\s+опытом\b",
        r"(?<!\w)плюсы\s+и\s+минусы\b",
        r"(?<!\w)стоит\s+ли\s+(?:использовать|переходить|выбирать|брать)\b",
        r"(?<!\w)сравнени[ея]\b",
        r"(?<!\w)обсуждени[ея]\b",
        r"(?<!\w)новост[ьи]\b",
        r"(?<!\w)статья\b",
        r"(?<!\w)релиз\b",
        r"(?<!\w)обзор\b",
        r"(?<!\w)туториал\b",
        r"(?<!\w)как\s+я\s+(?:сделал|написал|собрал|запустил)\b",
        r"(?<!\w)мы\s+(?:сделали|запустили|собрали|разработали)\b",
        r"(?<!\w)я\s+(?:сделал|написал|собрал|запустил|разработал)\b",
        r"(?<!\w)представляю\b",
        r"(?<!\w)почему\s+(?:не|бы|это|так)\b",
        r"(?<!\w)зачем\s+(?:нужен|нужна|нужно|использовать)\b",
        r"(?<!\w)vs\.?\b",
        r"(?<!\w)what\s+do\s+you\s+think\b",
        r"(?<!\w)thoughts\s*\?",
        r"(?<!\w)show\s+hn\b",
        r"(?<!\w)(?:i|we)\s+(?:built|made|launched|created|released)\b",
        r"(?<!\w)(?:launching|introducing|announcing)\s+(?:my|our|a|an|the)\b",
        r"(?<!\w)(?:my|our)\s+new\s+(?:project|app|tool|product|saas|startup)\b",
        r"(?<!\w)weekend\s+project\b",
        r"(?<!\w)side\s+project\b",
        r"(?<!\w)tutorial\b",
        r"(?<!\w)opinion\b",
        r"(?<!\w)discussion\b",
        r"(?<!\w)benchmark\b",
        r"(?<!\w)review\b",
        r"(?<!\w)ask\s+hn\b",
        r"(?<!\w)who\s+else\b",
    ]
)

PAID_PATTERNS = _compile(
    [
        r"(?<!\w)(?:готов(?:ы)?\s+(?:заплатить|оплатить)|оплачу|оплатим|заплачу|заплатим|за\s+оплату|на\s+платной\s+основе|платная\s+(?:задача|работа|разработка)|с\s+оплатой|по\s+договорной\s+цене)\b",
        r"(?<!\w)(?:willing|happy|ready|glad)\s+to\s+pay\b",
        r"(?<!\w)(?:will\s+pay|i(?:'ll| will)\s+pay|we(?:'ll| will)\s+pay|paying\s+for|paid\s+(?:gig|project|work|task|opportunity|job)|for\s+pay|compensat(?:e|ed|ion)|fair\s+rate|market\s+rate|good\s+money)\b",
        r"(?<!\w)budget\b",
        r"(?<!\w)(?:бюджет|гонорар|смета|ставка)\b",
        r"(?<!\w)(?:заплатить|оплатить|оплата|вознограждение)\b",
        r"(?<!\w)bounty\s*[:$]",
        r"(?<!\w)(?:bounty|reward|funding)\s+(?:available|is\s+available|offered|for\s+the\s+fix)\b",
    ]
)

UNPAID_PATTERNS = _compile(
    [
        r"(?<!не\s)(?<!\w)бесплатно\b",
        r"(?<!\w)без\s+оплаты\b",
        r"(?<!\w)за\s+спасибо\b",
        r"(?<!\w)за\s+отзыв\b",
        r"(?<!\w)(?:за|на)\s+долю\b",
        r"(?<!\w)за\s+процент\b",
        r"(?<!\w)на\s+энтузиазме\b",
        r"(?<!\w)(?<!not\s)for\s+free\b",
        r"(?<!\w)unpaid\b",
        r"(?<!\w)volunteer\b",
        r"(?<!\w)equity\s+only\b",
        r"(?<!\w)(?:revshare|revenue\s+share|profit\s+share)\b",
        r"(?<!\w)for\s+exposure\b",
        r"(?<!\w)(?:no\s+pay|not\s+paid|pro\s+bono)\b",
    ]
)

PROHIBITED_PATTERNS = _compile(
    [
        r"(?<!\w)обход\w*\s+(?:капч\w*|блокиров\w*|ограничен\w*|защит\w*|бан\w*|авторизац\w*)",
        r"(?<!\w)(?:bypass|circumvent|evade)\s+(?:captcha|ban|restriction|security|paywall|2fa)",
        r"(?<!\w)(?:взлом\w*|hack\s+(?:into|account|someone)|ddos|keylogger|spyware|stealer|carding|кардинг|обнал|doxx\w*|пробив\w*|слив\s+баз|слить\s+баз)",
        r"(?<!\w)(?:накрут\w*|buy\s+followers|fake\s+reviews|фейковые\s+отзывы)",
        r"(?<!\w)(?:голосован\w*|проголосовать|накрутить\s+голос\w*)",
        r"(?<!\w)(?:gmail|google)[^.\n]{0,80}(?:активност\w*|последн\w+\s+вход|дата\s+создания\s+аккаунта)",
        r"(?<!\w)(?:dox|доксинг|xss\s+exploit|sql\s*injection\s+tool)",
        r"(?<!\w)(?:оставить|написать|опубликовать)\s+(?:\w+\s+){0,3}отзыв\w*",
        r"(?<!\w)(?:сбор|организовать\s+сбор)\s+(?:\d+\s+)?оценок\b",
        r"(?<!\w)(?:скрыт\w+|тайно)\w*\s+(?:просмотр|мониторинг|слежк)\w*|просмотр\w*\s+экран\w*\s+(?:ПК|пользовател\w*|сотрудник\w*)",
        r"(?<!\w)фарм\w*\s+(?:аккаунт|верт|токен|бонус|кэшбэк|крипт)\w*",
        r"(?:скрипт\w*|бот\w*|автоматизац\w*|фарм\w*)[^.\n]{0,60}(?:регистрац\w+|создани\w+|фарм\w*)\s+аккаунт\w*",
    ]
)

# Deliverables that are clearly not development/automation work. They lower
# feasibility only when no concrete development deliverable is found.
NON_IT_PATTERNS = _compile(
    [
        # Design / print / illustration
        r"(?<!\w)(?:дизайн[\s-]*(?:проект\w*|логотип\w*|баннер\w*|упаковк\w*|персонаж\w*|интерьер\w*|помещен\w*|открытк\w*|карточк\w*|креатив\w*|макет\w*|цифров\w+\s+платформ\w*)|дизайнер\w*|отрисова\w*|нарисова\w*|иллюстрац\w*|инфографик\w*|дизайн\s+и\s+\d+\+?\s*карточ\w*|карточк\w*\s+(?:товар\w*|для\s+маркетплейс\w*)|логотип\w*|баннер\w*|ретуш\w*|фотошоп\w*|полиграф\w*|предпечатн\w*|верстк\w+\s+журнал\w*|открытк\w*|презентац\w*|персонаж\w*\s+blender|blender|shape\s*keys)\b",
        # Video / audio / music production (not domain mentions like "bot with music overlay")
        r"(?<!\w)(?:видеомонтаж\w*|монтаж\w*\s+(?:видео|ролик\w*|reels)|смонтировать\s+(?:\w+\s+){0,2}(?:видео|ролик\w*|reels)|(?:создать|сделать|создание|создани\w+)\s+(?:\w+\s+){0,3}(?:видео|видеоролик\w*|видеоанонс\w*|рилс\w*|reels|трейлер\w*|анимац\w*)|видеоролик\w*|видеоанонс\w*|рекламн\w+\s+ролик\w*|трейлер\w*|анимац\w*|3d[\s-]*модел\w*|3d[\s-]*стикер\w*|3д[\s-]*модел\w*|solidworks|cad[\s-]*модел\w*|озвучк\w*|озвучить\s+(?:\w+\s+){0,2}(?:текст|ролик|игр\w*|видео)|сочин\w+\s+музык\w*|аранжиров\w*|снять\s+.*(?:ноты|табы)|очистка\s+и\s+улучшение\s+звука)\b",
        # SEO / marketing / content / SMM / traffic
        r"(?<!\w)(?:семантическ\w+\s+ядр\w*|кластеризац\w*|seo\b|продвижен\w*|раскрутк\w*|реклам\w*|маркетинг\w*|смм\b|smm\b|таргет\w*|монетизац\w*|google\s*adsense|adwords|google\s*ads|яндекс\s*директ\w*|директолог\w*|youtube|ютуб\w*|наполнени\w+\s+(?:\w+\s+){0,2}(?:сайта|страниц|канала|контентом|карточек)|наполнить\s+(?:сайт|страниц\w*|канал)|размещени\w+\s+(?:карточек|компаний|статей|объявлений|товаров)|публикац\w*\s+(?:статей|постов|новостей)|email[\s/-]*маркетинг|sms[\s/-]*маркетинг|viber[\s/-]*маркетинг|рассылк\w*\s+по\s+базе|привлечени\w+\s+(?:клиент|пользовател|подписчик|трафик)\w*|olx|авито|avito|лидогенерац\w*|трафик\w*|контент[\s-]*план\w*|написани\w+\s+(?:текст|стат|контент)\w*|текст\w*\s+на\s+заказ|копирайт\w*|рерайт\w*|продающ\w+\s+текст\w*|стать\w+\s+на\s+сайт|статьи\s+на\s+сайт|написание\s+статей|блогер\w*|автор\w*\s+рубрик\w*|вести\s+(?:канал|групп\w*|соцсет\w*)|smm-специалист\w*)\b",
        # Translation / copy / offline / admin
        r"(?<!\w)(?:переводчик\w*|перевод\w*\s+(?:с|на|текст)|бухгалтер\w*|юрист\w*|юридическ\w*|налогов\w*|аудит\w*|репетитор\w*|обучени\w+\s+сотрудник\w*|курьер\w*|водител\w*|перевозк\w*|пошив\w*|кройк\w*|ремонт\w*\s+(?:квартир|дом|авто|техник)|строител\w*|отдел\w+\s+продаж|холодн\w+\s+звонк\w*|обзвон\w*|колл[\s-]*центр\w*|виртуальн\w+\s+ассистент\w*|администратор\w*\s+сайта|модератор\w*|набор\s+текста|data\s+entry)\b",
        # Engineering / architecture / CAD / hardware
        r"(?<!\w)(?:стади\w+\s+рд|рабоч\w+\s+документац\w*|проектн\w+\s+документац\w*|раздел\w*\s+(?:ар|пзу|ов|вк|эом|сс|пб|оос|пз|кр|кж|км|гп|тх)\b|\bпзу\b|архитектурн\w+\s+(?:проект\w*|планирован\w*|раздел\w*)|проект\w*\s+дома|проектирован\w+\s+(?:дом|здан|сооружен|систем\w*\s+накоплен)|ситуационн\w+\s+план\w*|схем\w+\s+демонтаж\w*|схем\w+\s+планировочн\w*|генплан\w*|благоустройств\w*|наружн\w+\s+сет\w*|водоснабжен\w*|канализац\w*|электроснабжен\w*|теплоснабжен\w*|вентиляц\w*|отоплен\w*|чертеж\w*|autocad|archicad|revit|компас\s*3d|solidworks|\bcad\b|\bbim\b|инженерн\w+\s+(?:проект\w*|изыскан\w*|расчет\w*)|конструктор\w*\s+(?:авиацион|газотурбин|механ|прибор)|электрощит\w*|газотурбин\w*|кровл\w+\s+храм\w*|купол\w*|esp32|arduino|микроконтроллер\w*|нагрудн\w+\s+датчик\w*|датчик\w*\s+дыхания|пайк\w*|hardware|embedded)\b",
        # Research / recruiting / UX participation
        r"(?<!\w)(?:hr[\s-]*задач\w*|рекрутинг\w*|подбор\s+персонал\w*|найм\s+сотрудник\w*|оценк\w+\s+(?:сайта|востребованност\w*|рынка|проекта|конкурент\w*)|маркетингов\w+\s+исследован\w*|исследован\w+\s+(?:рынка|востребованност\w*|аудитор\w*)|анализ\w*\s+(?:рынка|конкурент\w*)|участи\w+\s+в\s+(?:ux|юзабилити|маркетингов)\w*\s+тестирован\w*|ux[\s-]*тестирован\w*|пройти\s+опрос|участи\w+\s+в\s+опрос\w*|консультац\w+\s+по\s+подбору\s+оборудован\w*)\b",
        # English non-IT deliverables
        r"(?<!\w)(?:logo\s+design|graphic\s+design|illustrat\w*|video\s+edit\w*|video\s+creation|video\s+production|animation|3d\s+model\w*|photo\s+edit\w*|retouch\w*|banner\s+design|presentation\s+design)\b",
        r"(?<!\w)(?:translat\w*|copywrit\w*|blog\s+post\w*|article\s+writing|seo\s+(?:text|optimization|audit|strategy)|social\s+media\s+market\w*|smm|ads\s+manager|marketing\s+(?:campaign|strategy|research)|voice[\s-]?over|music\s+production|email\s+marketing|lead\s+generation|youtube\s+(?:channel|monetization))\b",
        r"(?<!\w)(?:accountant|bookkeep\w*|lawyer|legal\s+advice|tax\s+(?:return|advice)|tutor|virtual\s+assistant|data\s+entry|courier|driver|on[\s-]?site|in[\s-]?person|physically|relocat\w*|recruit\w*|ux\s+testing|participate\s+in\s+(?:a\s+)?(?:survey|research|study))\b",
    ]
)

# Concrete development deliverables that can outweigh an incidental non-IT word
# (e.g. "разработка сайта с SEO" or "вёрстка страниц сайта").
DEV_DELIVERABLE_PATTERNS = _compile(
    [
        r"(?<!\w)(?:разработ\w+|созда\w+|сдела\w+|напис\w+|собра\w+|запрограммиров\w+|доработ\w+|исправ\w+|отлад\w+|реализовать|реализуем|реализуйте|внедр\w+|автоматизир\w+|интеграц\w+|подключ\w+|сверста\w*)\s+(?:[^\s]+\s+){0,4}(?:(?:[A-Za-zА-Яа-яЁё0-9]+-)?бот\w*|[\w-]*(?:сайт|скрипт|парсер|сервис|интеграц|систем|приложен|программ|модул|плагин|автоматизац|лендинг|магазин|портал|панел|таблиц|отч[её]т|интерфейс)\w*|api\b|crm\b|dashboard\b|дашборд\w*|mvp\b|saas\b|баз\w*\s+данных|веб[\s-]?интерфейс\w*)\b",
        r"(?<!\w)(?:нужен|нужна|нужно|требуется|ищу|ищем|looking\s+for|need|build|develop|create|automate|integrate|fix|write)\b[^.\n]{0,90}\b(?:developer|programmer|freelancer|bot|script|parser|scraper|website|web\s+app|saas|mvp|api|integration|automation|crm|dashboard|telegram|python|ai\s+agent|llm|database)\b",
        r"(?<!\w)(?:разработка|создание|доработка|настройка|интеграция|автоматизация|верстка)\s+(?:[^\s]+\s+){0,2}(?:(?:[A-Za-zА-Яа-яЁё0-9]+-)?бот\w*|[\w-]*(?:сайт|скрипт|парсер|сервис|интеграц|систем|приложен|программ|модул|лендинг|магазин|портал|панел|таблиц|интерфейс)\w*|api\b|crm\b)\b",
        r"(?<!\w)(?:верстк\w*|сверста\w*)\b(?!\s+(?:журнал\w*|каталог\w*|книг\w*|газет\w*|брошюр\w*|листовок\w*|буклет\w*))",
    ]
)

# Non-development tasks that must not be rescued by incidental dev words
# elsewhere in the text (e.g. "привести клиентов на создание сайта").
NON_DEV_HARD = _compile(
    [
        r"(?<!\w)(?:привести\s+клиент\w*|плачу\s+за\s+(?:каждую\s+)?(?:сделк|лид|заявк)\w*|за\s+каждую\s+(?:закрыт\w+\s+)?сделку|партн[её]рск\w+\s+(?:программ|вознагражден)\w*|\bcpa\b|процент\s+с\s+продаж)\b",
        r"(?<!\w)(?:семантическ\w+\s+ядр\w*|кластеризац\w+\s+запрос\w*)\b",
        r"(?<!\w)(?:монетизац\w+\s+(?:youtube|ютуб|канал)\w*|(?:подключ\w+|привязк\w+)\s+(?:\w+\s+){0,2}google\s*adsense)\b",
        r"(?<!\w)(?:обработк\w+\s+(?:\w+\s+){0,3}фотограф\w*|создани\w+\s+(?:\w+\s+){0,3}фотограф\w*|фотореалистичн\w+\s+изображен\w*|предметн\w+\s+съемк\w*)\b",
        r"(?<!\w)(?:дизайн[\s-]*проект\w*|дизайн[\s-]*проект\w*\s+помещен\w*)\b",
        r"(?<!\w)(?:зарегистрироваться\s+(?:на|в)\s+(?:\w+\s+){0,2}(?:сайт|сервис|приложен|бирж|магазин|платформ)\w*)\b",
        r"(?<!\w)(?:р[оа]змещени\w+\s+(?:\d+\s+)?(?:карточек|компаний|объявлений|товаров))\b",
        r"(?<!\w)(?:hr[\s-]*задач\w*|рекрутинг\w*|подбор\s+персонал\w*|найм\s+сотрудник\w*)\b",
        r"(?<!\w)(?:участи\w+\s+в\s+(?:ux|юзабилити|маркетингов)\w*\s+тестирован\w*|ux[\s-]*тестирован\w*|пройти\s+опрос)\b",
        # Academic writing / research / admin / affiliate marketing / design roles
        r"(?<!\w)(?:academic\s+writing|research\s+writing|qualitative\s+research|quantitative\s+(?:analysis|research)|mixed[\s-]methods|literature\s+review|research\s+proposal|content\s+writing|copywriting|ghostwrit\w*|article\s+writing|blog\s+writing|script\s+writing|writing\s+and\s+research)\b",
        r"(?<!\w)(?:home\s+care|operations\s+manager|administrative\s+support|virtual\s+assistant|staff\s+scheduling|records\s+management|data\s+entry|bookkeeping|payroll|billing\s+support)\b",
        r"(?<!\w)(?:affiliate\s+market\w*|lead\s+generation|link\s+building|social\s+media\s+market\w*|digital\s+marketing|internet\s+marketing|conversion\s+rate\s+optimization|drive\s+(?:website\s+)?signups|bring\s+targeted\s+traffic)\b",
        r"(?<!\w)(?:веб|web|ui|ux|графическ\w*|цифров\w*)[\s-]*дизайнер\w*|дизайнер\w*\s+(?:сайта|интерфейса|лендинга|упаковки|бренда)|нужен\s+дизайнер|ищу\s+дизайнера|looking\s+for\s+(?:a\s+)?(?:web|ui|ux|graphic)?\s*designer\b|designer\s+needed\b",
        # Legal / labour / accounting
        r"(?<!\w)(?:увольнени\w+|сокращени\w+\s+(?:штата|численности|сотрудник\w*)|выходное\s+пособие|трудов\w+\s+(?:спор\w*|договор\w*|книжк\w*)|юридическ\w+\s+(?:консультац\w*|помощ\w*|услуг\w*)|юрист\w*|адвокат\w*|судебн\w+\s+(?:иск\w*|спор\w*|разбирательств\w*)|исковое\s+заявление|наследственн\w+|банкротств\w+\s+физическ\w*|налогов\w+\s+(?:декларац\w*|вычет\w*|консультац\w*)|бухгалтерск\w+\s+(?:учет\w*|услуг\w*|сопровожд\w*))\b",
        # Manual QA / usability review / mystery shopping
        r"(?<!\w)(?:глазами\s+(?:владельца|клиента|пользователя|покупателя)|провер\w+\s+(?:онлайн[\s-]?сервис|сайт|приложение|сервис)\s+глазами|юзабилити|usability\s+test\w*|mystery\s+shopper|тайный\s+покупатель)\b",
        # Engineering schematics
        r"(?<!\w)(?:p&id|аксонометри\w*|схем\w+\s+обвязки|ведомост\w+\s+материалов|битумн\w+\s+[её]мкост\w*|цистерн\w+\s+лвж|лвж\b|монтажн\w+\s+схем\w+|спецификаци\w+\s+материалов|тепломеханическ\w*)\b",
        # Translation tasks in other languages (bounties etc.)
        r"(?<!\w)(?:traducci[oó]n|traducir|übersetz\w*|traduction|translation\s+bounty|bounty[^.\n]{0,60}translation|перевод\w*\s+(?:текст\w*|стат\w*|ингл\w*|испан\w*|англ\w*|немец\w*|кит\w*|документ\w*))\b",
    ]
)

# --------------------------------------------------------------------------
# Publication type signals (keep categories separate from each other)
# --------------------------------------------------------------------------

CLOSED_PATTERNS = _compile(
    [
        r"(?<!\w)(?:заказ|вакансия|позиция|тема|проект|заявка)\s+(?:уже\s+)?(?:закрыт\w*|не\s+актуал\w*)\b",
        r"(?<!\w)(?:уже\s+)?(?:наняли|нашли)\s+(?:исполнител\w*|разработчик\w*|подрядчик\w*|специалист\w*|человека)\b",
        r"(?<!\w)(?:исполнитель|разработчик|подрядчик|специалист)\s+(?:уже\s+)?найден\w*\b",
        r"(?<!\w)(?:больше\s+не\s+актуально|вопрос\s+закрыт|уже\s+не\s+ищу|отбой|тема\s+закрыта)\b",
        r"(?<!\w)(?:position|vacancy|role|job|order|request|gig)\s+(?:is\s+|has\s+been\s+)?(?:closed|filled|taken|cancelled|canceled)\b",
        r"(?<!\w)(?:already\s+(?:hired|found\s+(?:someone|a\s+developer|a\s+freelancer))|no\s+longer\s+(?:looking|hiring|needed)|not\s+needed\s+anymore)\b",
    ]
)

VACANCY_PATTERNS = _compile(
    [
        r"(?<!\w)(?:вакансия|в\s+штат|на\s+постоянную\s+работу|полная\s+занятость|полный\s+день|сменный\s+график|трудовой\s+договор|оформление\s+по\s+тк|соцпакет|соц\.?\s*пакет|оклад|зарплата|заработная\s+плата|з/п|присылайте\s+резюме|резюме\s+на\s+почту|cv\s+на\s+почту)\b",
        r"(?<!\w)(?:full[\s-]?time|part[\s-]?time|permanent|salaried|salary|annual\s+compensation|benefits|401k|health\s+insurance|paid\s+time\s+off|pto|apply\s+now|send\s+(?:your\s+)?(?:resume|cv)|resume\s+to|job\s+description|now\s+hiring|join\s+our\s+team|open\s+position)\b",
        r"(?<!\w)(?:hiring|vacancy|job)\s*[:\-—]\s*(?:senior|junior|middle|lead|staff|principal)?\s*[\w/+-]*\s*(?:developer|engineer|programmer|designer|architect|devops|analyst)\b[^\n]{0,80}\b(?:remote|onsite|hybrid|full[\s-]?time|salary|equity|benefits|usd|eur|rub)\b",
    ]
)

COLLABORATION_PATTERNS = _compile(
    [
        r"(?<!\w)(?:соосновател\w*|co-?founder\w*)\b",
        r"(?<!\w)(?:ищу|ищем|нужен|нужна)\s+(?:партн[её]р\w*|компаньон\w*|соучастник\w*)\b",
        r"(?<!\w)партн[её]р\w*\s+(?:по\s+бизнесу|по\s+проекту|в\s+проект|для\s+проекта|в\s+стартап)\b",
        r"(?<!\w)предлагаю\s+сотрудничество\b",
        r"(?<!\w)(?:join|partner\s+with)\s+(?:me|us|my|our)\s+(?:startup|project|team|venture|business)\b",
        r"(?<!\w)(?:looking\s+for|seeking)\s+(?:a\s+)?(?:co-?founder|business\s+partner|partner\s+for\s+(?:my|our)\s+(?:startup|project))\b",
        r"(?<!\w)(?:collaboration\s+(?:offer|proposal)|let'?s\s+build\s+(?:something|a\s+startup)\s+together)\b",
        r"(?<!\w)(?:it|tech(?:nical)?|business|development)\s+partner\s+to\s+build\b",
        r"(?<!\w)partner\s+to\s+build\s+something\b",
        r"(?<!\w)build\s+(?:something|new\s+projects?|projects?)\s+together\b",
        r"(?<!\w)working\s+together[^.\n]{0,90}long[\s-]?term\b",
        r"(?<!\w)long[\s-]term\s+(?:partner|collaboration|cooperation|working\s+relationship)\b",
    ]
)

EDUCATIONAL_PATTERNS = _compile(
    [
        r"(?<!\w)(?:хочу\s+научиться|как\s+научиться|с\s+чего\s+начать|где\s+начать\s+учиться|для\s+уч[её]бы|учебн\w+|курсов\w+\s+(?:проект|работа)|дипломн\w+|домашн\w+\s+задани\w*|лабораторн\w+|студент\w*|объясните|помогите\s+разобраться|как\s+работает|туториал|урок\s+по|репетитор\w*)\b",
        r"(?<!\w)(?:how\s+(?:do|can|should)\s+i\s+learn|where\s+to\s+start\s+learning|learn(?:ing)?\s+to\s+(?:code|program|build)|beginner\s+question|homework|assignment|coursework|thesis|student\s+project|for\s+(?:a\s+)?(?:class|course|university)|tutorial\s+for|teach\s+me)\b",
    ]
)

IDEA_PATTERNS = _compile(
    [
        r"(?<!\w)(?:есть\s+идея|идея\s+(?:стартапа|проекта|сервиса|бота|приложения)|как\s+вам\s+идея|что\s+думаете\s+(?:об|о|насч[её]т)|хочу\s+обсудить|стоит\s+ли\s+(?:делать|запускать|создавать|строить)|имеет\s+ли\s+смысл|насколько\s+перспективн\w+|кто-нибудь\s+делал\s+подобн\w*)\b",
        r"(?<!\w)(?:validate\s+my\s+idea|roast\s+my\s+idea|idea\s+for\s+(?:a|an)\s+(?:app|startup|service|saas|bot)|what\s+do\s+you\s+think\s+(?:of|about)|thoughts\s+on\s+(?:this|my)\s+idea|would\s+this\s+work|is\s+it\s+worth\s+building|is\s+there\s+a\s+market\s+for|feedback\s+on\s+my\s+idea)\b",
        # "Someday I want to build..." — not a request right now (low priority).
        r"(?<!\w)(?:когда-нибудь|когда-то|со\s+временем|в\s+будущем|в\s+перспективе|когда\s+будет\s+время|однажды)\b[^.\n]{0,70}(?:хочу|хотел\s+бы|хотела\s+бы|планирую|мечтаю|создать|сделать|запустить|построить|приложение|сайт|сервис|бот)\b",
        r"(?<!\w)(?:someday|one\s+day|in\s+the\s+future|eventually|some\s+time\s+later)\b[^.\n]{0,70}(?:want|would\s+like|plan|hope|build|create|launch|make|app|website|startup|service)\b",
    ]
)

SPAM_PATTERNS = _compile(
    [
        r"(?<!\w)(?:заработок\s+в\s+интернете|пассивный\s+доход|доход\s+без\s+вложений|крипто[\s-]*сигнал\w*|инвестиции\s+под\s+\d+|розыгрыш\w*|ставки\s+на\s+спорт|казино|подпишись\s+на\s+канал|переходи\s+по\s+ссылке\s+в\s+профиле|пиши\s+в\s+лс\s+заработок|научу\s+зарабатывать)\b",
        r"(?<!\w)(?:earn\s+money\s+fast|work\s+from\s+home\s+and\s+earn|passive\s+income\s+system|airdrop\s+(?:hunt|farm)|crypto\s+signals|get\s+rich\s+quick|dm\s+me\s+to\s+earn|subscribe\s+to\s+my\s+channel|giveaway|betting\s+tips)\b",
    ]
)

# Site promotion / SEO tasks. They override incidental web-development words
# ("создал сайт") ONLY when no non-web development deliverable (bot/script/API/
# automation/AI/app) is requested — a bot "для продвижения магазина" stays a bot.
PROMO_TASK_HARD = _compile(
    [
        r"(?<!\w)(?:раскрутк\w+\s+(?:сайта|бизнеса|проекта|группы)|продвижени\w+\s+(?:сайта|бизнеса|товара|услуг|магазина|канала)|seo[\s-]?продвижени\w*)\b",
    ]
)
_NONWEB_DEV_RE = re.compile(
    r"(?<!\w)(?:бот\w*|bot\w*|скрипт\w*|script\w*|парсер\w*|parser\w*|api\b|crm\b|автоматизац\w*|automation\b|"
    r"интеграц\w*|integrat\w*|приложен\w*|app\b|dashboard|дашборд\w*|saas\b|mvp\b|"
    r"баз\w*\s+данных|database|excel|таблиц\w*|sheets)\b",
    re.IGNORECASE,
)

# Automated digests / alert bots / meta-discussions that may quote buyer-like
# phrases but are not buyers themselves.
SPAM_HARD_PATTERNS = _compile(
    [
        r"(?<!\w)(?:active\s+)?bounty\s+(?:alert|scan)\b",
        r"(?<!\w)new\s+opportunit\w+\s+found\b",
        r"(?<!\w)(?:generated|created|written)\s+by\s+(?:ai|claude|codex|gpt|bot)\b",
        r"(?<!\w)(?:auto[\s-]?generated|automated)\s+(?:digest|report|alert|newsletter)\b",
        r"(?<!\w)(?:daily|weekly|tech\s+community|news)\s+(?:digest|radar)\b",
        r"(?<!\w)false[\s-]?positive\s+(?:allowlist|filter|detection|issue|example)s?\b",
        r"(?<!\w)allowlist\s+by\s+(?:company|name|keyword)\b",
    ]
)

# Niche domains where software execution is not a realistic fit.
SPECIALIZED_PATTERNS = _compile(
    [
        r"(?<!\w)(?:lean\s*4|lean\s+theorem|theorem\s+prov\w*|formal\s+verification|soundness|coq\b|isabelle\b|доказательств\w+\s+теорем\w*|верификац\w+\s+код\w*|smt\s+solver|sat\s+solver)\b",
    ]
)

HARDWARE_PATTERNS = _compile(
    [
        r"(?<!\w)(?:esp32|arduino|микроконтроллер\w*|датчик\w*|плат\w*\s+разработк\w*|сборк\w+\s+(?:устройств|датчик|плат|электроник)\w*|пайк\w*|hardware|embedded|прошивк\w+\s+микроконтроллер\w*)\b",
    ]
)
MOBILE_PATTERNS = _compile(
    [
        r"(?<!\w)(?:мобильн\w+\s+приложен\w*|разработк\w+\s+мобильн\w+\s+приложен\w*|ios\b|android\b|flutter|react\s+native|kotlin|swift)\b",
    ]
)

PHYSICAL_PATTERNS = _compile(
    [
        r"(?<!\w)(?:поездк\w*|находиться\s+в|нужно\s+быть\s+в|выезд\w*|на\s+месте|офис\w*|физическ\w*|курьер\w*|переводчик\w+\s+в)\b",
        r"(?<!\w)(?:on[\s-]?site|in[\s-]?person|physically|relocat\w*|must\s+be\s+located)\b",
    ]
)

# --------------------------------------------------------------------------
# Service classification
# --------------------------------------------------------------------------

SERVICE_PATTERNS: dict[ServiceCategory, list[tuple[re.Pattern[str], float]]] = {}


def _svc(cat: ServiceCategory, patterns: list[tuple[str, float]]) -> None:
    SERVICE_PATTERNS[cat] = [(re.compile(p, re.IGNORECASE | re.UNICODE), w) for p, w in patterns]


_svc(
    ServiceCategory.TELEGRAM_BOT,
    [
        (r"(?<!\w)(?:telegram|телеграм\w*|телега|тг)[\s-]*(?:бот\w*|bot\w*)", 4.0),
        (r"(?<!\w)(?:tg|тг)[\s-]*бот\w*", 4.0),
        (r"(?<!\w)(?:telegram|телеграм\w*)\s+(?:mini\s*app|мини[\s-]?апп\w*|web\s*app|веб[\s-]?апп\w*)", 3.0),
        (r"(?<!\w)(?:mini\s*apps?|мини[\s-]?приложен\w*)\s+(?:для\s+)?(?:telegram|телеграм\w*)", 3.0),
        (r"(?<!\w)t\.me/", 1.0),
        (r"(?<!\w)(?:бот\w*|bot\w*)\s+(?:для\s+)?(?:телеграм\w*|telegram|тг|tg)", 2.5),
        (r"(?<!\w)(?:чат[\s-]?бот\w*|chatbot\w*)", 1.5),
        (r"(?<!\w)(?:discord|whatsapp|вк|vk|max)[\s-]*бот\w*", 2.0),
    ],
)
_svc(
    ServiceCategory.AI_AGENT,
    [
        (r"(?<!\w)(?:ai|ии|иишн)[\s-]*агент\w*", 3.0),
        (r"(?<!\w)ai[\s-]*agents?\b", 3.0),
        (r"(?<!\w)(?:llm|large\s+language\s+model|gpt|chatgpt|openai|langchain|llamaindex|rag|embedding\w*|векторн\w+\s+баз\w*|mcp)\b", 2.0),
        (r"(?<!\w)(?:нейросет\w*|нейронк\w*|искусственн\w+\s+интеллект\w*|машинн\w+\s+обучени\w*|ml)\b", 1.5),
        (r"(?<!\w)(?:промпт\w*|prompt\w*|fine[\s-]?tun\w*|дообучен\w*)", 1.5),
    ],
)
_svc(
    ServiceCategory.AUTOMATION,
    [
        (r"(?<!\w)автоматизац\w*", 2.5),
        (r"(?<!\w)автоматизировать\b", 2.5),
        (r"(?<!\w)(?:automation|automate|automating)\b", 2.5),
        (r"(?<!\w)(?:парсер\w*|парсинг\w*|спарсить|распарсить|scrap(?:e|er|ing))\b", 2.5),
        (r"(?<!\w)(?:n8n|zapier|make\.com|workflow|бизнес[\s-]?процесс\w*|воронк\w*|рассылк\w*|рутин\w*|ручн\w+\s+(?:работ\w*|перенос\w*|обработк\w*))\b", 2.0),
        (r"(?<!\w)(?:вручную|перенос\w*\s+заказ\w*|заказ\w*\s+в\s+(?:таблиц\w*|excel|google\s*sheets)|интеграц\w*\s+с\s+google\s*sheets)\b", 1.8),
        (r"(?<!\w)(?:crm|битрикс\w*|amocrm|амо\s*crm|webhook\w*|вебхук\w*|синхронизац\w*|выгрузк\w*)\b", 1.5),
    ],
)
_svc(
    ServiceCategory.PYTHON,
    [
        (r"(?<!\w)(?:python|питон\w*|django|fastapi|flask|pandas|numpy|selenium|playwright)\b", 2.5),
        (r"(?<!\w)(?:aiogram|telethon|pyrogram)\b", 1.5),
        (r"(?<!\w)(?:скрипт\w*|script\w*|макрос\w*)\b", 1.8),
        (r"(?<!\w)(?:бот\w*|парсер\w*|скрипт\w*)\s+(?:\w+\s+){0,3}на\s+(?:python|питон\w*)", 3.2),
        (r"(?<!\w)(?:доработ\w+\s+кода|исправ\w+\s+кода|редактирован\w+\s+кода|напис\w+\s+кода|код\s+на)\b", 1.6),
    ],
)
_svc(
    ServiceCategory.WEB,
    [
        (r"(?<!\w)(?:сайт\w*|лендинг\w*|landing\s+page\w*|website\w*|веб[\s-]?сайт\w*|интернет[\s-]?магазин\w*)\b", 2.5),
        (r"(?<!\w)(?:wordpress|вордпресс|tilda|тильда|shopify|webflow|react|next\.js|vue|nuxt|html|css|javascript|typescript|frontend|фронтенд\w*|верстк\w*|верстальщик\w*)\b", 2.2),
        (r"(?<!\w)(?:веб[\s-]?разработ\w*|web\s+develop\w*|редизайн\s+сайта|доработка\s+сайта|доработка\s+фронтенда|интерфейс\w*)\b", 2.0),
    ],
)
_svc(
    ServiceCategory.ECOMMERCE,
    [
        (r"(?<!\w)(?:интернет[\s-]?магазин\w*|online\s+store|online\s+shop|e-?commerce|ecommerce|woocommerce|shopify|маркетплейс\w*|marketplace)\b", 3.2),
        (r"(?<!\w)(?:магазин\w*\s+(?:на|под)\s+(?:wordpress|woocommerce|shopify|bitrix|битрикс|tilda|тильда)|сайт[\s-]?магазин\w*|корзин\w*\s+(?:товаров|покупок)|оформлени\w+\s+заказ\w*)\b", 2.6),
    ],
)
_svc(
    ServiceCategory.PARSER,
    [
        (r"(?<!\w)(?:парсер\w*|парсинг\w*|спарсить|распарсить|пропарсить|scrap(?:e|er|ing)|crawler\w*|краулер\w*|обход\w*\s+сайт\w*|сбор\w*\s+данных\s+с\s+сайт\w*)\b", 3.4),
        (r"(?<!\w)(?:парсер\w*|парсинг\w*|scrap\w*)\s+(?:\w+\s+){0,4}(?:на\s+)?(?:python|питон\w*)", 3.6),
        (r"(?<!\w)(?:собира\w+|собрать|выгруж\w+|выгрузить|спарсить)\s+(?:данн\w+|товар\w+|цен\w+|объявлен\w+|контакт\w+|информаци\w+|лид\w+|отзыв\w+|ваканс\w+)\s+(?:с|из)\s+\S+", 2.8),
    ],
)
_svc(
    ServiceCategory.BUGFIX,
    [
        (r"(?<!\w)(?:исправ\w+|почин\w+|фикс\w*|fix)\s+(?:ошибк\w*|баг\w*|bug\w*|проблем\w*|косяк\w*|глюк\w*|код\w*|бот\w*|скрипт\w*|сайт\w*)", 4.2),
        (r"(?<!\w)(?:fix\s+(?:a|my|the|this)?\s*(?:bug|error|issue|code|bot|script|site|website|app))\b", 4.2),
        (r"(?<!\w)(?:баг\w*|ошибк\w*|глюк\w*|не\s+работает|сломал\w*|debug|отлад\w*|bugfix|bug\s*fix|hotfix)\b", 2.2),
    ],
)
_svc(
    ServiceCategory.SAAS,
    [
        (r"(?<!\w)(?:saas|mvp|веб[\s-]?приложен\w*|web\s*app\w*|webapp\w*)\b", 2.5),
        (r"(?<!\w)(?:личн\w+\s+кабинет\w*|dashboard|дашборд\w*|платформ\w*|подписк\w*|subscription\w*|микросервис\w*|full[\s-]?stack|фуллстак\w*)\b", 2.0),
        (r"(?<!\w)(?:стартап\w*|startup\w*)\b", 1.4),
    ],
)
_svc(
    ServiceCategory.DOCS,
    [
        (r"(?<!\w)(?:документ\w*|document\w*|pdf|docx|word|распозна\w*|ocr|скани\w*|бланк\w*|накладн\w*|счет\w*|счёт\w*|акт\w*|договор\w*|invoice\w*|заявлен\w*|анкет\w*|справк\w*)\b", 2.0),
        (r"(?<!\w)(?:обработк\w+\s+документ\w*|автоматизац\w+\s+документ\w*|формирован\w+\s+документ\w*|документооборот\w*)\b", 3.0),
    ],
)
_svc(
    ServiceCategory.API,
    [
        (r"(?<!\w)api\b", 2.5),
        (r"(?<!\w)(?:интеграц\w*|integrat\w*|webhook\w*|вебхук\w*|обмен\s+данными|подключ\w+\s+к\s+(?:api|сервис|систем|crm|1с))\b", 2.0),
        (r"(?<!\w)(?:amocrm|битрикс\w*|bitrix|1с|1c|ozon|wildberries|маркетплейс\w*|rest|graphql|soap)\b", 1.4),
    ],
)
_svc(
    ServiceCategory.TABLES,
    [
        (r"(?<!\w)(?:google\s*(?:таблиц\w*|sheets)|гугл[\s-]*таблиц\w*|excel|таблиц\w*|sheets|notion|airtable|smartsheet|clickup)\b", 2.0),
        (r"(?<!\w)(?:сводн\w+\s+таблиц\w*|формул\w*|автоматизац\w+\s+отч[её]т\w*|отч[её]т\w*\s+в\s+(?:excel|sheets|таблиц\w*))\b", 1.8),
    ],
)
_svc(
    ServiceCategory.OTHER,
    [
        (r"(?<!\w)(?:программ\w*\s+для\s+(?:бизнеса|компании|магазина|уч[её]та|склада|салона)|по\s+для\s+бизнеса|custom\s+software|business\s+software|internal\s+tool)\b", 2.5),
        (r"(?<!\w)(?:разработ\w+|напис\w+|созда\w+|нужн\w+)\s+(?:программ\w+|приложен\w+|по)\b", 1.2),
    ],
)

SERVICE_PRIORITY = [
    ServiceCategory.BUGFIX,
    ServiceCategory.TELEGRAM_BOT,
    ServiceCategory.AI_AGENT,
    ServiceCategory.PARSER,
    ServiceCategory.AUTOMATION,
    ServiceCategory.ECOMMERCE,
    ServiceCategory.API,
    ServiceCategory.TABLES,
    ServiceCategory.DOCS,
    ServiceCategory.SAAS,
    ServiceCategory.PYTHON,
    ServiceCategory.WEB,
    ServiceCategory.OTHER,
]

RECOMMENDED_SERVICES: dict[ServiceCategory, str] = {
    ServiceCategory.TELEGRAM_BOT: "Разработка Telegram-бота",
    ServiceCategory.AI_AGENT: "Разработка AI-агента",
    ServiceCategory.AUTOMATION: "Автоматизация бизнес-процесса",
    ServiceCategory.PYTHON: "Python-разработка / скрипт",
    ServiceCategory.WEB: "Разработка сайта / веб-интерфейса",
    ServiceCategory.ECOMMERCE: "Разработка интернет-магазина",
    ServiceCategory.PARSER: "Разработка парсера / сбор данных",
    ServiceCategory.BUGFIX: "Исправление ошибок и доработка",
    ServiceCategory.SAAS: "MVP / небольшой SaaS",
    ServiceCategory.DOCS: "Обработка и автоматизация документов",
    ServiceCategory.API: "Интеграция API",
    ServiceCategory.TABLES: "Автоматизация таблиц",
    ServiceCategory.OTHER: "Разработка под задачу",
    ServiceCategory.NONE: "Не определена",
}

# --------------------------------------------------------------------------
# Urgency
# --------------------------------------------------------------------------

URGENCY_HIGH_RU = _compile(
    [
        r"(?<!\w)(?:очень\s+)?срочн\w*",
        r"(?<!\w)asap\b",
        r"(?<!\w)(?:сегодня|сегодня-завтра|до\s+завтра|к\s+завтрашнему|завтра\s+утром|до\s+конца\s+дня)\b",
        r"(?<!\w)(?:горит|немедленно|прямо\s+сейчас|максимально\s+быстро|в\s+кратчайшие\s+сроки)\b",
        r"(?<!\w)в\s+течение\s+(?:\d+|одного|двух|тр[её]х|суток|дня|часа|часов)\b",
        r"(?<!\w)за\s+\d+\s*(?:час\w*|день|дня|дней|суток)\b",
        r"(?<!\w)дедлайн\s*(?:—|-|:)?\s*(?:сегодня|завтра|до|на\s+этой\s+неделе)\b",
    ]
)
URGENCY_HIGH_EN = _compile(
    [
        r"(?<!\w)(?:asap|urgent(?:ly)?|immediately|right\s+away|right\s+now|emergency|rush\s+(?:job|order|project))\b",
        r"(?<!\w)(?:by\s+tomorrow|by\s+end\s+of\s+day|by\s+eod|eod|today|tonight)\b",
        r"(?<!\w)within\s+(?:\d+|a|one|two|24)\s*(?:hours?|hrs?|days?)\b",
        r"(?<!\w)deadline\s*(?:is|:)?\s*(?:today|tomorrow|tonight|eod|this\s+week)\b",
        r"(?<!\w)(?:need\s+it|needed)\s+(?:today|tomorrow|asap|urgently|right\s+away)\b",
    ]
)
URGENCY_MEDIUM_RU = _compile(
    [
        r"(?<!\w)(?:на\s+этой\s+неделе|до\s+конца\s+недели|в\s+ближайшие\s+(?:дни|дня|неделю)|в\s+течение\s+недели|на\s+следующей\s+неделе)\b",
        r"(?<!\w)(?:быстро|скоро|в\s+сжатые\s+сроки|ограничен\w+\s+по\s+времени)\b",
        r"(?<!\w)(?:нужно|надо)\s+(?:быстро|в\s+ближайшее\s+время)\b",
    ]
)
URGENCY_MEDIUM_EN = _compile(
    [
        r"(?<!\w)(?:this\s+week|by\s+(?:friday|the\s+end\s+of\s+the\s+week|next\s+week)|within\s+(?:a\s+few\s+days|the\s+week|\d+\s+days?)|next\s+week)\b",
        r"(?<!\w)(?:soon|quickly|fast|tight\s+(?:deadline|timeline)|short\s+timeline|time[\s-]sensitive)\b",
        r"(?<!\w)(?:need\s+it\s+soon|as\s+soon\s+as\s+possible)\b",
    ]
)
URGENCY_LOW_RU = _compile(
    [
        r"(?<!\w)(?:не\s+срочно|не\s+к\s+спеху|без\s+спешки|в\s+течение\s+месяца|гибк\w+\s+срок\w*|сроки\s+гибк\w*|не\s+горит|в\s+перспективе|долгосрочн\w*)\b",
    ]
)
URGENCY_LOW_EN = _compile(
    [
        r"(?<!\w)(?:no\s+rush|not\s+urgent|flexible\s+(?:timeline|deadline|schedule)|whenever|no\s+deadline|long[\s-]term|in\s+the\s+coming\s+months?)\b",
    ]
)

# --------------------------------------------------------------------------
# Budget parsing
# --------------------------------------------------------------------------

CURRENCY_CODE = {
    "руб": "RUB", "руб.": "RUB", "рублей": "RUB", "рубля": "RUB", "рубль": "RUB", "₽": "RUB", "rub": "RUB", "rur": "RUB", "р.": "RUB",
    "$": "USD", "usd": "USD", "доллар": "USD", "долларов": "USD", "долл.": "USD", "долл": "USD", "баксов": "USD", "бакс": "USD",
    "€": "EUR", "eur": "EUR", "евро": "EUR",
    "₴": "UAH", "uah": "UAH", "грн": "UAH", "грн.": "UAH", "гривен": "UAH",
    "₸": "KZT", "kzt": "KZT", "тенге": "KZT",
    "£": "GBP", "gbp": "GBP", "фунтов": "GBP",
    "zł": "PLN", "zl": "PLN", "pln": "PLN", "злотых": "PLN",
}

NUM = r"(?:\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
SUFFIX = r"(?:\s*(?:к|k|тыс\.?|тысяч\w*))?"
CUR_WORD = r"(?:руб(?:\.|лей|ля|ль)?|rub|rur|долл(?:ар\w*|\.)?|бакс\w*|usd|eur|евро|грн\.?|гривен\w*|uah|тенге|kzt|фунтов|gbp|pln|zł|злотых|р\.)"
CUR_SYM = r"(?:₽|\$|€|₴|₸|£)"

_BUDGET_KEYWORD = (
    r"(?<!\w)(?:бюджет\w*|оплат[ауы]|заплач[уи]|заплатим|готов\w*\s+(?:заплатить|оплатить)|"
    r"выделил\w*|располага\w*|цена|стоимость|смета|гонорар|ставка|"
    r"budget|paying|will\s+pay|pay|rate|price|compensation|offer|bounty)"
)

# Range without keyword, e.g. "бюджет от 10 000 до 20 000 руб" or "$100-$200".
_RANGE_RE = re.compile(
    rf"(?P<c1>{CUR_SYM})?\s*(?P<n1>{NUM})(?P<s1>{SUFFIX})?\s*(?P<w1>{CUR_WORD})?\s*"
    rf"(?:до|[-–—]|to)\s*(?P<c2>{CUR_SYM})?\s*(?P<n2>{NUM})(?P<s2>{SUFFIX})?\s*(?P<w2>{CUR_WORD})?",
    re.IGNORECASE | re.UNICODE,
)
# Keyword followed by an amount, e.g. "бюджет: 600 ₽", "budget is up to $500".
_KEYWORD_BUDGET_RE = re.compile(
    rf"(?P<kw>{_BUDGET_KEYWORD})"
    rf"(?:\s*(?:[:=—–-]|is|of|составляет|на|в\s+районе|около|примерно|порядка|about|around)){{0,2}}\s*"
    rf"(?P<leading>до|от|не\s+более|максимум|минимум|up\s+to|from|max|min|starting\s+at)?\s*"
    rf"(?P<cur>{CUR_SYM})?\s*(?P<num>{NUM})(?P<suffix>{SUFFIX})?\s*(?P<cur2>{CUR_WORD}|{CUR_SYM})?",
    re.IGNORECASE | re.UNICODE,
)
# Currency symbol directly attached: "$500", "500$", "500 ₽", "₽500".
_SYMBOL_BUDGET_RE = re.compile(
    rf"(?P<c1>{CUR_SYM})\s*(?P<n1>{NUM})(?P<s1>{SUFFIX})?|(?P<n2>{NUM})(?P<s2>{SUFFIX})?\s*(?P<c2>{CUR_SYM})",
    re.IGNORECASE | re.UNICODE,
)
# Amount + currency code: "700UAH", "50 000 руб", "500 USD".
_CODE_BUDGET_RE = re.compile(
    rf"(?P<num>{NUM})(?P<suffix>{SUFFIX})?\s*(?P<cur>{CUR_WORD})",
    re.IGNORECASE | re.UNICODE,
)


def _to_float(number: str, suffix: str | None = None) -> float | None:
    raw = (number or "").replace("\u00a0", " ").replace(" ", "")
    # "1,500" / "45,000.50" use commas as thousands separators; "1,5" is decimal.
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
        raw = raw.replace(",", "")
    else:
        raw = raw.replace(",", ".")
    try:
        value = float(raw)
    except ValueError:
        return None
    suffix_norm = squeeze(suffix or "")
    if suffix_norm.startswith(("к", "k", "тыс")):
        value *= 1000.0
    if not math.isfinite(value) or value <= 0 or value > 1e12:
        return None
    return value


def _currency_from(token: str | None) -> str | None:
    if not token:
        return None
    key = squeeze(token).rstrip(".")
    if key in CURRENCY_CODE:
        return CURRENCY_CODE[key]
    for prefix, code in CURRENCY_CODE.items():
        if key.startswith(prefix):
            return code
    return None


def _snippet(text: str, start: int, end: int, width: int = 45) -> str:
    left = max(0, start - width)
    right = min(len(text), end + width)
    return re.sub(r"\s+", " ", text[left:right]).strip(" ,;:-")[:180]


def _range_has_context(text: str, match: re.Match[str]) -> bool:
    before = text[max(0, match.start() - 55) : match.start()].lower()
    has_kw = bool(re.search(_BUDGET_KEYWORD, before))
    has_cur = any(match.group(g) for g in ("c1", "w1", "c2", "w2"))
    return has_kw or has_cur


@dataclass
class BudgetExtraction:
    budget: BudgetInfo = field(default_factory=BudgetInfo)
    paid_mention: bool = False
    currency_assumed: bool = False


def extract_budget(text: str, language: str, *, is_order_listing: bool = False, allow_bare_code: bool = False) -> BudgetExtraction:
    """Extract only explicitly stated budgets. Never invents a number."""
    text = normalize_text(text)
    paid_mention = bool(_matches(PAID_PATTERNS, text))
    if not text:
        return BudgetExtraction(BudgetInfo(), paid_mention)

    def finalize(
        min_v: float | None,
        max_v: float | None,
        currency: str | None,
        evidence: str,
        assumed: bool,
    ) -> BudgetExtraction:
        if not currency:
            currency = "RUB" if language == "ru" else "USD"
            assumed = True
        return BudgetExtraction(
            BudgetInfo(stated=True, min=min_v, max=max_v, currency=currency, evidence=evidence),
            paid_mention=paid_mention or True,
            currency_assumed=assumed,
        )

    # 1) Explicit range "X до Y" / "X-Y" with currency or budget context.
    symbol_spans = [(m.start(), m.end()) for m in _SYMBOL_BUDGET_RE.finditer(text)]
    for m in _RANGE_RE.finditer(text):
        if any(s <= m.start() and m.end() <= e for s, e in symbol_spans):
            continue
        if not _range_has_context(text, m):
            continue
        n1 = _to_float(m.group("n1"), m.group("s1"))
        n2 = _to_float(m.group("n2"), m.group("s2"))
        if n1 is None or n2 is None:
            continue
        if n1 < 10 or n2 < 10:
            continue
        if n2 < n1:
            n1, n2 = n2, n1
        cur = (
            _currency_from(m.group("w1"))
            or _currency_from(m.group("w2"))
            or _currency_from(m.group("c1"))
            or _currency_from(m.group("c2"))
        )
        return finalize(n1, n2, cur, _snippet(text, m.start(), m.end()), cur is None)

    # 2) Keyword + amount (including "до X", "от X").
    for m in _KEYWORD_BUDGET_RE.finditer(text):
        n = _to_float(m.group("num"), m.group("suffix"))
        if n is None or n < 10:
            continue
        # Guard against obviously non-monetary numbers (years, quantities).
        tail = text[m.end() : m.end() + 22].lower()
        if re.match(r"\s*(?:год|лет|года|дн|дней|шт|человек|hours?|days?|weeks?|months?|years?|%)", tail):
            continue
        leading = squeeze(m.group("leading") or "")
        max_v: float | None = n
        min_v: float | None = n
        if leading in {"до", "не более", "максимум", "up to", "max"}:
            min_v = None
        elif leading in {"от", "from", "min", "минимум", "starting at"}:
            max_v = None
        cur = _currency_from(m.group("cur2")) or _currency_from(m.group("cur"))
        return finalize(min_v, max_v, cur, _snippet(text, m.start(), m.end()), cur is None)

    # 3) Currency symbol directly attached: $500 / 500$ / 500₽.
    for m in _SYMBOL_BUDGET_RE.finditer(text):
        if m.group("c1"):
            n = _to_float(m.group("n1"), m.group("s1"))
            cur = _currency_from(m.group("c1"))
        else:
            n = _to_float(m.group("n2"), m.group("s2"))
            cur = _currency_from(m.group("c2"))
        if n is None or not cur:
            continue
        # Avoid "$5 latte" style noise.
        if cur in {"USD", "EUR", "GBP"} and n < 20:
            continue
        if cur in {"RUB", "UAH", "KZT"} and n < 100:
            continue
        return finalize(n, n, cur, _snippet(text, m.start(), m.end()), False)

    # 4) Amount + currency code ("700UAH", "50 000 руб", "500 USD").
    for m in _CODE_BUDGET_RE.finditer(text):
        if any(s <= m.start() and m.end() <= e for s, e in symbol_spans):
            continue
        n = _to_float(m.group("num"), m.group("suffix"))
        cur = _currency_from(m.group("cur"))
        if n is None or not cur:
            continue
        if cur in {"USD", "EUR", "GBP"} and n < 10:
            continue
        if cur in {"RUB", "UAH", "KZT"} and n < 50:
            continue
        before = text[max(0, m.start() - 55) : m.start()].lower()
        context = bool(re.search(_BUDGET_KEYWORD, before))
        if context or allow_bare_code or is_order_listing:
            return finalize(n, n, cur, _snippet(text, m.start(), m.end()), False)

    return BudgetExtraction(BudgetInfo(), paid_mention=paid_mention)


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------

def _category_for(text: str) -> tuple[ServiceCategory, dict[str, float]]:
    scores: dict[ServiceCategory, float] = {}
    for cat, patterns in SERVICE_PATTERNS.items():
        score = 0.0
        for pattern, weight in patterns:
            if pattern.search(text):
                score += weight
        if score > 0:
            scores[cat] = score
    if not scores:
        return ServiceCategory.NONE, {}
    best_cat = max(scores, key=lambda c: (scores[c], -SERVICE_PRIORITY.index(c)))
    return best_cat, scores


def _first_sentences(text: str, limit: int = 260) -> str:
    clean = normalize_text(strip_urls(text))
    if not clean:
        return ""
    clean = re.sub(r"[#*_`>]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    parts = re.split(r"(?<=[.!?])\s+", clean)
    out = ""
    for part in parts:
        if not part.strip():
            continue
        candidate = f"{out} {part}".strip()
        if len(candidate) > limit and out:
            break
        out = candidate
        if len(out) >= limit:
            break
    return truncate(out or clean, limit)


def _task_summary(title: str, body: str, category: ServiceCategory) -> str:
    title_clean = re.sub(r"\s+", " ", normalize_text(strip_urls(title))).strip(" -—|")
    body_clean = normalize_text(strip_urls(body))
    title_is_meta = bool(re.search(r"\[(?:hiring|task|request|for hire|offer)\]|бюджет\s*:", title_clean, re.IGNORECASE))
    title_core = re.sub(r"^\[[^\]]+\]\s*", "", title_clean).strip()
    if title_core and len(title_core) <= 150 and not title_is_meta or (title_core and len(title_core) <= 90):
        extra = ""
        if body_clean and squeeze(title_core) not in squeeze(body_clean)[: max(80, len(title_core) + 15)]:
            first = _first_sentences(body_clean, 160)
            if first and squeeze(first) != squeeze(title_core):
                extra = f" — {first}"
        summary = f"{title_core}{extra}"
        return truncate(summary, 280)
    if body_clean:
        return _first_sentences(body_clean, 260)
    return truncate(title_core or title_clean, 260)


# --------------------------------------------------------------------------
# Structured extraction: specialist, deadline, requirements (only explicit facts)
# --------------------------------------------------------------------------

_SPECIALIST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p, re.IGNORECASE | re.UNICODE), label)
    for p, label in [
        (r"(?<!\w)(?:python|питон)[\s-]*(?:разработчик\w*|программист\w*|developer\w*|dev\b)", "Python-разработчик"),
        (r"(?<!\w)(?:веб|web)[\s-]*(?:разработчик\w*|программист\w*|developer\w*)", "Веб-разработчик"),
        (r"(?<!\w)(?:frontend|фронтенд|front[\s-]?end)[\s-]*(?:разработчик\w*|программист\w*|developer\w*)", "Frontend-разработчик"),
        (r"(?<!\w)(?:backend|бэкенд|бекенд|back[\s-]?end)[\s-]*(?:разработчик\w*|программист\w*|developer\w*)", "Backend-разработчик"),
        (r"(?<!\w)(?:full[\s-]?stack|фулл?[\s-]?стек|фуллстак\w*)[\s-]*(?:разработчик\w*|программист\w*|developer\w*)?", "Full-stack разработчик"),
        (r"(?<!\w)(?:мобильн\w+\s+разработчик\w*|ios[\s-]?разработчик\w*|android[\s-]?разработчик\w*|flutter[\s-]?разработчик\w*|react\s+native[\s-]?разработчик\w*|mobile\s+developer\w*)", "Мобильный разработчик"),
        (r"(?<!\w)(?:1с|1c)[\s-]*(?:разработчик\w*|программист\w*|специалист\w*)", "1С-программист"),
        (r"(?<!\w)(?:devops|девопс)[\s-]*(?:инженер\w*|engineer\w*|специалист\w*)?", "DevOps-инженер"),
        (r"(?<!\w)(?:системн\w+\s+администратор\w*|sysadmin|сисадмин\w*|server\s+administrator\w*)", "Системный администратор"),
        (r"(?<!\w)(?:тестировщик\w*|qa[\s-]*(?:инженер\w*|engineer\w*|специалист\w*)|manual\s+qa\w*)", "Тестировщик / QA"),
        (r"(?<!\w)(?:разработчик\w*\s+(?:telegram[\s-]*бот\w*|телеграм[\s-]*бот\w*|тг[\s-]*бот\w*|бот\w*)|(?:telegram|телеграм\w*|тг)[\s-]*бот\w*\s+разработчик\w*|bot\s+developer\w*)", "Разработчик Telegram-ботов"),
        (r"(?<!\w)(?:разработчик\w*\s+(?:сайт\w*|интернет[\s-]?магазин\w*)|(?:wordpress|битрикс|bitrix|tilda|тильда|shopify)[\s-]*(?:разработчик\w*|специалист\w*))", "Разработчик сайтов"),
        (r"(?<!\w)(?:автоматизатор\w*|automation\s+engineer\w*|специалист\w*\s+по\s+автоматизации)", "Специалист по автоматизации"),
        (r"(?<!\w)(?:data\s+scientist\w*|ml[\s-]*(?:инженер\w*|engineer\w*|разработчик\w*)|machine\s+learning\s+engineer\w*)", "ML / Data Science инженер"),
        (r"(?<!\w)(?:системн\w+\s+аналитик\w*|бизнес[\s-]?аналитик\w*|data\s+analyst\w*|аналитик\w*\s+данных)", "Аналитик"),
        (r"(?<!\w)(?:веб[\s-]?дизайнер\w*|web\s+designer\w*|ui/?ux[\s-]?дизайнер\w*|графическ\w+\s+дизайнер\w*|дизайнер\w*|designer\w*)", "Дизайнер"),
        (r"(?<!\w)(?:копирайтер\w*|copywriter\w*|редактор\w*)", "Копирайтер / редактор"),
        (r"(?<!\w)(?:seo[\s-]?специалист\w*|seo\s+specialist\w*|seo[\s-]?оптимизатор\w*)", "SEO-специалист"),
        (r"(?<!\w)(?:маркетолог\w*|marketer\w*|digital[\s-]?маркетолог\w*|таргетолог\w*|smm[\s-]?специалист\w*)", "Маркетолог"),
        (r"(?<!\w)(?:видеомонтаж[её]р\w*|монтаж[её]р\w*\s+видео|video\s+editor\w*)", "Видеомонтажёр"),
        (r"(?<!\w)(?:переводчик\w*|translator\w*)", "Переводчик"),
        (r"(?<!\w)(?:юрист\w*|адвокат\w*|lawyer\w*)", "Юрист"),
        (r"(?<!\w)(?:бухгалтер\w*|accountant\w*)", "Бухгалтер"),
        (r"(?<!\w)(?:менеджер\w*\s+проектов?|project\s+manager\w*|проджект[\s-]?менеджер\w*)", "Менеджер проектов"),
        (r"(?<!\w)(?:программист\w*)", "Программист"),
        (r"(?<!\w)(?:разработчик\w*)", "Разработчик"),
        (r"(?<!\w)(?:software\s+engineer\w*|инженер[\s-]?программист\w*)", "Software Engineer"),
        (r"(?<!\w)(?:developer\w*)", "Developer"),
        (r"(?<!\w)(?:programmer\w*)", "Programmer"),
        (r"(?<!\w)(?:специалист\w*)", "Специалист"),
        (r"(?<!\w)(?:фрилансер\w*|freelancer\w*)", "Фрилансер"),
        (r"(?<!\w)(?:команда\s+разработчиков|команду\s+разработчиков|студия\s+разработки|студию\s+разработки|агентство\s+разработки)", "Команда / студия"),
    ]
]

_DEADLINE_PATTERNS = [
    re.compile(p, re.IGNORECASE | re.UNICODE)
    for p in [
        r"(?<!\w)(?:срок\s*(?:выполнения|сдачи|реализации|проекта)?|дедлайн|сроки)\s*[:\-—–]?\s*(?:до\s+)?[^.\n;!?]{2,60}",
        r"(?<!\w)до\s+\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?(?!\d)",
        r"(?<!\w)до\s+(?:понедельника|вторника|среды|четверга|пятницы|субботы|воскресенья|завтра|послезавтра|конца\s+(?:недели|месяца|дня|года)|начала\s+(?:недели|месяца)|концу\s+(?:недели|месяца|года))(?:\s+\d{1,2}[./]\d{1,2})?",
        r"(?<!\w)до\s+\d{1,2}\s+(?:сентября|октября|ноября|декабря|января|февраля|марта|апреля|мая|июня|июля|августа)\b",
        r"(?<!\w)(?:в\s+течение|в\s+течении|за|через)\s+\d+\s*(?:час\w*|день|дня|дней|суток|недел\w*|месяц\w*|год\w*|лет)\b",
        r"(?<!\w)(?:на\s+этой|на\s+следующей|на\s+ближайшей)\s+неделе\b",
        r"(?<!\w)(?:к|до)\s+(?:концу|началу|середине)\s+(?:недели|месяца|года|сентября|октября|ноября|декабря|января|февраля|марта|апреля|мая|июня|июля|августа)\b",
        # English
        r"(?<!\w)(?:deadline|due\s+date|timeframe|timeline)\s*(?:is|:|-|—)?\s*[^.\n;!?]{2,60}",
        r"(?<!\w)(?:by|before|until)\s+(?:tomorrow|next\s+(?:week|month)|(?:the\s+)?end\s+of\s+(?:the\s+)?(?:week|month)|monday|tuesday|wednesday|thursday|friday|saturday|sunday|eod|\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?)",
        r"(?<!\w)(?:within|in)\s+\d+\s*(?:hours?|hrs?|days?|weeks?|months?)\b",
    ]
]

_REQ_BLOCK_HEADER_RE = re.compile(
    r"^(?:требования|что\s+нужно|что\s+надо|нам\s+нужно|нужно|необходимо|задача|задачи|функционал|тз|техническое\s+задание|requirements?|what\s+we\s+need|tasks?)\s*[:\-—]\s*(.*)$",
    re.IGNORECASE | re.UNICODE,
)
_REQ_CUE_RE = re.compile(
    r"(?<!\w)(?:требования|что\s+нужно|что\s+надо|нужно|надо|необходимо|задача|функционал|сценари\w*|опыт|знани\w*|уметь|требу\w*|должен|должна|должны|нужен|нужна|нужны|requirements?|must|should|need\s+to|we\s+need|you\s+will|skills?|experience)\b",
    re.IGNORECASE | re.UNICODE,
)
_REQ_SKIP_RE = re.compile(
    r"^\s*(?:если\b|пишите\b|пиши\b|обращайтесь\b|свяжитесь\b|контакты?\b|для\s+связи\b|бюджет\b|цена\b|стоимость\b|оплата\b|гонорар\b|#\w+)",
    re.IGNORECASE | re.UNICODE,
)
_REQ_BUDGET_ONLY_RE = re.compile(
    r"^\s*(?:бюджет|цена|стоимость|оплата|гонорар)\b[^.;!?]{0,90}$", re.IGNORECASE | re.UNICODE
)


def _split_sentences(value: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", value or "") if s.strip()]


def extract_specialist(text: str) -> str | None:
    """Canonical label of the specialist explicitly requested in the text."""
    if not text:
        return None
    for pattern, label in _SPECIALIST_PATTERNS:
        if pattern.search(text):
            return label
    return None


def extract_deadline(text: str) -> str | None:
    """Deadline phrase only when the publication explicitly states a timeframe."""
    clean = normalize_text(text)
    if not clean:
        return None
    for pattern in _DEADLINE_PATTERNS:
        match = pattern.search(clean)
        if match:
            value = re.sub(r"\s+", " ", match.group(0)).strip(" -—:;,.!?")
            if 2 <= len(value) <= 70:
                return value
    return None


def extract_requirements(text: str) -> list[str]:
    """Short requirement/task sentences explicitly present in the publication."""
    clean = normalize_text(text)
    if not clean:
        return []
    items: list[str] = []

    def add(raw: str) -> None:
        value = re.sub(r"^[\s\-–—•*·\d.)]+", "", raw).strip()
        value = re.sub(r"[#*_`>]+", " ", value)
        value = re.sub(r"\s+", " ", value).strip(" -—:;,")
        if not value or len(value) < 6 or len(value) > 240:
            return
        low = value.lower()
        if _REQ_SKIP_RE.search(value) or _REQ_BUDGET_ONLY_RE.search(value):
            return
        if any(low == existing.lower() or (low in existing.lower() and len(low) < 25) for existing in items):
            return
        items.append(value)

    in_block = False
    for line in clean.splitlines():
        line = line.strip()
        if not line:
            in_block = False
            continue
        header = _REQ_BLOCK_HEADER_RE.match(line)
        if header:
            rest = header.group(1).strip()
            if rest:
                for sentence in _split_sentences(rest):
                    add(sentence)
            in_block = True
            if len(items) >= 6:
                break
            continue
        bullet = bool(re.match(r"^[-–—•*·]\s+", line))
        if in_block:
            if _REQ_SKIP_RE.search(line) or _REQ_BUDGET_ONLY_RE.search(line):
                in_block = False
                continue
            for sentence in _split_sentences(line):
                add(sentence)
            if not bullet and line.endswith(".") and len(line) > 80:
                in_block = False
        else:
            for sentence in _split_sentences(line):
                if _REQ_CUE_RE.search(sentence) and not _REQ_SKIP_RE.search(sentence):
                    add(sentence)
        if len(items) >= 6:
            break
    return items[:6]


def _urgency_for(text: str, language: str) -> tuple[Urgency, float, list[str]]:
    low_patterns = URGENCY_LOW_RU + URGENCY_LOW_EN
    low_hits = _matches(low_patterns, text)
    working = text
    for p in low_patterns:
        working = p.sub(" ", working)
    high_patterns = URGENCY_HIGH_RU + URGENCY_HIGH_EN
    medium_patterns = URGENCY_MEDIUM_RU + URGENCY_MEDIUM_EN
    high_hits = _matches(high_patterns, working)
    medium_hits = _matches(medium_patterns, working)
    if high_hits:
        return Urgency.HIGH, (1.0 if len(high_hits) >= 2 else 0.88), high_hits
    if medium_hits and not low_hits:
        return Urgency.MEDIUM, 0.55, medium_hits
    if low_hits:
        return Urgency.LOW, 0.1, low_hits
    return Urgency.UNKNOWN, 0.25, []


def _specificity(text: str, category: ServiceCategory, budget_stated: bool) -> float:
    body = normalize_text(strip_urls(text))
    n = len(body)
    score = 0.12
    if n >= 70:
        score += 0.12
    if n >= 160:
        score += 0.12
    if n >= 350:
        score += 0.12
    if n >= 700:
        score += 0.06
    if n < 45:
        score -= 0.15
    # Technical keyword richness across all services.
    tech_hits = 0
    for patterns in SERVICE_PATTERNS.values():
        for pattern, _ in patterns:
            if pattern.search(body):
                tech_hits += 1
    score += min(0.24, tech_hits * 0.05)
    if re.search(r"(?<!\w)(?:чтобы|для\s+того\s+чтобы|требования|тз|техническое\s+задание|функционал|сценари\w*|интеграц\w*\s+с|должен|должна|должно|нужно|необходимо|so\s+that|requirements?|spec|must|should|features?|deliverables?)\b", body, re.IGNORECASE):
        score += 0.08
    if re.search(r"\n\s*[-•*\d]", text) or len(re.findall(r"[;\n]", text)) >= 3:
        score += 0.05
    if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:пользовател|заказ|товар|запис|строк|страниц|позиц|users?|orders?|items?|pages?|integrations?|ботов|сайтов|язык)", body, re.IGNORECASE):
        score += 0.06
    if "http://" in body or "https://" in body:
        score += 0.03
    if budget_stated:
        score += 0.04
    if category in {ServiceCategory.NONE, ServiceCategory.OTHER} and tech_hits == 0:
        score = min(score, 0.25)
    return round(max(0.05, min(0.97, score)), 3)


def _complexity(text: str, category: ServiceCategory) -> Complexity:
    low_hits = len(re.findall(
        r"(?<!\w)(?:небольш\w*|прост\w*|маленьк\w*|мини|одностраничн\w*|лендинг\w*|быстр\w*|small|simple|quick|tiny|basic|one[\s-]?page|lightweight)\b",
        text,
        re.IGNORECASE,
    ))
    high_hits = len(re.findall(
        r"(?<!\w)(?:high[\s-]?load|высоконагруж\w*|enterprise|корпоративн\w*|маркетплейс\w*|мобильн\w+\s+приложен\w*|\bios\b|\bandroid\b|микросервис\w*|архитектур\w*|блокчейн\w*|web3|машинн\w+\s+обучени\w*|\bml\b|erp|sap|полный\s+цикл|с\s+нуля|платформ\w*|complex|scalable|distributed|kubernetes|k8s|multi[\s-]?tenant|highly\s+available)\b",
        text,
        re.IGNORECASE,
    ))
    api_count = len(re.findall(r"(?<!\w)api\b", text, re.IGNORECASE)) + len(re.findall(r"(?<!\w)интеграц\w*", text, re.IGNORECASE))
    if api_count >= 3:
        high_hits += 1
    if category == ServiceCategory.SAAS:
        high_hits += 1
    if len(text) > 1500:
        high_hits += 1
    if high_hits >= 2:
        return Complexity.HIGH
    if high_hits == 0 and low_hits >= 1:
        return Complexity.LOW
    return Complexity.MEDIUM


def _fit_score(
    text: str,
    category: ServiceCategory,
    *,
    is_seller: bool,
    unpaid: bool,
    prohibited: bool,
    is_order_listing: bool,
    non_it_override: bool = False,
    non_it_hits: list[str] | None = None,
    dev_deliverable: bool | None = None,
) -> tuple[float, list[str]]:
    flags: list[str] = []
    if prohibited:
        flags.append("В запросе есть признаки недопустимых действий (обход защит, накрутка, взлом, сомнительный сбор данных).")
        return 0.05, flags
    if unpaid:
        flags.append("Есть признаки неоплачиваемой работы (бесплатно / за долю / без оплаты).")
    non_it_hits = _matches(NON_IT_PATTERNS, text) if non_it_hits is None else non_it_hits
    if dev_deliverable is None:
        dev_deliverable = bool(_matches(DEV_DELIVERABLE_PATTERNS, text))
    hardware_hits = _matches(HARDWARE_PATTERNS, text)
    mobile_hits = _matches(MOBILE_PATTERNS, text)
    specialized_hits = _matches(SPECIALIZED_PATTERNS, text)
    physical_hits = _matches(PHYSICAL_PATTERNS, text)
    base_by_cat = {
        ServiceCategory.TELEGRAM_BOT: 0.92,
        ServiceCategory.AI_AGENT: 0.9,
        ServiceCategory.AUTOMATION: 0.88,
        ServiceCategory.PYTHON: 0.9,
        ServiceCategory.WEB: 0.82,
        ServiceCategory.ECOMMERCE: 0.8,
        ServiceCategory.PARSER: 0.88,
        ServiceCategory.BUGFIX: 0.85,
        ServiceCategory.SAAS: 0.84,
        ServiceCategory.DOCS: 0.84,
        ServiceCategory.API: 0.86,
        ServiceCategory.TABLES: 0.88,
        ServiceCategory.OTHER: 0.42,
        ServiceCategory.NONE: 0.06,
    }
    fit = base_by_cat[category]
    if non_it_override:
        fit = 0.06
        flags.append(
            "Задача не относится к разработке/автоматизации, которые можно выполнить программно "
            "(дизайн, тексты, видео, SEO/реклама, инженерные расчёты, офлайн-услуги и т.п.)."
        )
    elif category in {ServiceCategory.NONE, ServiceCategory.OTHER}:
        if non_it_hits:
            fit = 0.06
        elif category == ServiceCategory.OTHER:
            fit = 0.4
        if non_it_hits:
            flags.append("Задача выглядит не как разработка/автоматизация (дизайн, тексты, видео, офлайн-услуги и т.п.).")
    else:
        if non_it_hits:
            if dev_deliverable:
                fit -= min(0.28, 0.14 * len(non_it_hits))
            else:
                fit = min(fit, 0.22)
        if re.search(r"(?<!\w)(?:1с|1c)\b", text, re.IGNORECASE):
            fit -= 0.2
    if hardware_hits and not non_it_override:
        fit = min(fit, 0.32)
        flags.append("Похоже, нужна работа с физическим устройством/железом — это выходит за рамки типичных задач разработки и автоматизации.")
    if mobile_hits and not non_it_override:
        fit = min(fit, 0.55)
        flags.append("Мобильная разработка — смежная область; реальность сроков и стека стоит оценить отдельно.")
    if specialized_hits and not non_it_override:
        fit = min(fit, 0.3)
        flags.append("Узкоспециализированная задача (формальные доказательства / редкий стек) — оцените компетенции перед откликом.")
    if physical_hits:
        fit = min(fit, 0.18)
        flags.append("Похоже, требуется физическое присутствие или офлайн-услуга — это снижает выполнимость задачи.")
    if is_seller:
        fit = min(fit, 0.5)
    fit = max(0.03, min(0.97, fit))
    return round(fit, 3), flags


def _revenue_estimate(
    category: ServiceCategory,
    complexity: Complexity,
    language: str,
    budget: BudgetInfo,
    *,
    is_commercial: bool,
) -> RevenueEstimate:
    if not is_commercial:
        return RevenueEstimate()
    if budget.stated and (budget.min is not None or budget.max is not None):
        bmin, bmax = budget.min, budget.max
        if bmin is not None and bmax is not None:
            rmin, rmax = bmin, bmax
            rationale = "Оценка основана на бюджете, указанном заказчиком."
        elif bmax is not None:
            rmin = round(bmax * 0.5, 2)
            rmax = bmax
            rationale = "Верхняя граница — бюджет заказчика; нижняя граница условно взята как 50% от неё."
        else:
            rmin = rmax = bmin
            rationale = "Ориентир — минимальная сумма, указанная заказчиком."
        return RevenueEstimate(min=rmin, max=rmax, currency=budget.currency, rationale=rationale)

    currency = budget.currency if budget.currency else ("RUB" if language == "ru" else "USD")
    tables: dict[str, dict[ServiceCategory, tuple[float, float]]] = {
        "RUB": {
            ServiceCategory.TELEGRAM_BOT: (25000, 120000),
            ServiceCategory.AI_AGENT: (40000, 200000),
            ServiceCategory.AUTOMATION: (20000, 150000),
            ServiceCategory.PYTHON: (10000, 80000),
            ServiceCategory.WEB: (30000, 180000),
            ServiceCategory.ECOMMERCE: (50000, 300000),
            ServiceCategory.PARSER: (10000, 70000),
            ServiceCategory.BUGFIX: (5000, 50000),
            ServiceCategory.SAAS: (80000, 400000),
            ServiceCategory.DOCS: (15000, 100000),
            ServiceCategory.API: (20000, 120000),
            ServiceCategory.TABLES: (5000, 40000),
            ServiceCategory.OTHER: (10000, 80000),
            ServiceCategory.NONE: (10000, 80000),
        },
        "USD": {
            ServiceCategory.TELEGRAM_BOT: (300, 2500),
            ServiceCategory.AI_AGENT: (500, 5000),
            ServiceCategory.AUTOMATION: (300, 3000),
            ServiceCategory.PYTHON: (150, 2000),
            ServiceCategory.WEB: (500, 5000),
            ServiceCategory.ECOMMERCE: (800, 8000),
            ServiceCategory.PARSER: (150, 1500),
            ServiceCategory.BUGFIX: (100, 1000),
            ServiceCategory.SAAS: (1500, 15000),
            ServiceCategory.DOCS: (200, 2500),
            ServiceCategory.API: (300, 3000),
            ServiceCategory.TABLES: (100, 1000),
            ServiceCategory.OTHER: (200, 2000),
            ServiceCategory.NONE: (200, 2000),
        },
    }
    if currency not in tables:
        currency = "USD"
    lo, hi = tables[currency][category]
    mult = {Complexity.LOW: 0.65, Complexity.MEDIUM: 1.0, Complexity.HIGH: 1.6}[complexity]
    lo *= mult
    hi *= mult
    if currency == "RUB":
        lo = max(1000, round(lo / 1000) * 1000)
        hi = max(lo, round(hi / 1000) * 1000)
    else:
        lo = max(50, round(lo / 50) * 50)
        hi = max(lo, round(hi / 100) * 100)
    return RevenueEstimate(
        min=lo,
        max=hi,
        currency=currency,
        rationale="Расчётная вилка по категории задачи и сложности; это предположение, а не факт из публикации.",
    )


# --------------------------------------------------------------------------
# Main heuristic analyzer
# --------------------------------------------------------------------------

def _looks_like_promo(hits: list[str], text: str) -> bool:
    """Distinguish advertising/content marketing from a plain discussion."""
    probe = " ".join(hits) + " " + (text or "")[:260]
    return bool(
        re.search(
            r"how\s+to|why\s+hire|guide|top\s+\d+|offers?|contact\s+us|read\s+more|request\s+a\s+quote|book\s+a|"
            r"как\s+нанять|почему\s+стоит|руководство|подборка|рейтинг|закажите|оставьте\s+заявку|"
            r"мы\s+предлагаем|наша\s+компания|наше\s+агентство|продвижен|реклам",
            probe,
            re.IGNORECASE,
        )
    )


def analyze_heuristics(post: RawPost, contact: ContactInfo | None = None, *, is_order_listing: bool | None = None) -> LeadAnalysis:
    text = normalize_text(post.full_text)
    title_lower = squeeze(post.title)
    match_text = squeeze(text)
    # Content-based language detection only (never the site/country): ru / en / other.
    language = detect_language(text) if text else (post.language or "other")
    listing = post.is_order_listing if is_order_listing is None else is_order_listing
    contact = contact or ContactInfo()
    contact_access = evaluate_contact(post.source, contact)
    direct_contact = bool(contact_access.direct_contact)

    ru_strong = _matches(RU_BUYER_STRONG, text)
    en_strong = _matches(EN_BUYER_STRONG, text) + _matches(EN_WILLING_START, text)
    ru_medium = _matches(RU_BUYER_MEDIUM, text)
    en_medium = _matches(EN_BUYER_MEDIUM, text)
    strong_hits = ru_strong + en_strong
    medium_hits = ru_medium + en_medium

    seller_hard_hits = _matches(RU_SELLER_HARD, text) + _matches(EN_SELLER_HARD, text)
    seller_soft_hits = _matches(RU_SELLER_SOFT, text) + _matches(EN_SELLER_SOFT, text)
    non_buyer_hard_hits = _matches(NON_BUYER_HARD, text)
    # A title tag like "[For Hire]" is a hard seller signal even if the body is long.
    if re.match(r"^\s*[\[(]?\s*(?:for\s*hire|forhire|fh|for\s*hire\s*out)\s*[\])]?", title_lower):
        seller_hard_hits.append("for hire tag")

    discussion_hits = _matches(DISCUSSION_PATTERNS, text)
    unpaid_hits = _matches(UNPAID_PATTERNS, text)
    prohibited_hits = _matches(PROHIBITED_PATTERNS, text)
    paid_pattern_hits = _matches(PAID_PATTERNS, text)
    closed_hits = _matches(CLOSED_PATTERNS, text)
    vacancy_hits = _matches(VACANCY_PATTERNS, text)
    collaboration_hits = _matches(COLLABORATION_PATTERNS, text)
    educational_hits = _matches(EDUCATIONAL_PATTERNS, text)
    idea_hits = _matches(IDEA_PATTERNS, text)
    spam_hits = _matches(SPAM_PATTERNS, text)
    spam_hard_hits = _matches(SPAM_HARD_PATTERNS, text)
    budget_extraction = extract_budget(text, language, is_order_listing=listing)
    budget = budget_extraction.budget
    paid_mention = bool(paid_pattern_hits) or budget.stated or listing
    unpaid_only = bool(unpaid_hits) and not budget.stated and not any(
        re.search(r"готов\w*\s+(?:заплатить|оплатить)|willing\s+to\s+pay|happy\s+to\s+pay|will\s+pay|за\s+оплату|на\s+платной", h, re.IGNORECASE)
        for h in paid_pattern_hits
    )

    category, category_scores = _category_for(text)
    if not text:
        category = ServiceCategory.NONE
    non_it_hits = _matches(NON_IT_PATTERNS, text)
    non_dev_hard_hits = _matches(NON_DEV_HARD, text)
    promo_task_hits = _matches(PROMO_TASK_HARD, text)
    promo_override = bool(promo_task_hits) and not _NONWEB_DEV_RE.search(text)
    dev_deliverable = bool(_matches(DEV_DELIVERABLE_PATTERNS, text))
    # A clearly non-development deliverable (SEO, design, video, CAD, etc.)
    # overrides incidental IT keywords such as "сайт" or "Google".
    non_it_override = bool(non_dev_hard_hits) or (bool(non_it_hits) and not dev_deliverable) or promo_override
    if non_it_override:
        category = ServiceCategory.NONE

    seller_hard = bool(seller_hard_hits)
    non_buyer_hard = bool(non_buyer_hard_hits)
    hard_veto = seller_hard or non_buyer_hard
    seller_soft_penalty = min(0.24, 0.08 * len(seller_soft_hits)) if not hard_veto else 0.0
    discussion_penalty = min(0.25, 0.08 * len(discussion_hits)) if not non_buyer_hard else 0.0

    # Intent score
    if listing:
        strong_component = 0.62 if text else 0.0
    else:
        # One explicit buyer phrase is enough for a commercial request (0.48 > 0.45):
        # short Telegram posts like "Ищу разработчика." must still be recognized.
        strong_component = min(0.8, 0.48 * len(strong_hits))
    medium_component = min(0.30, 0.09 * len(medium_hits))
    service_bonus = 0.10 if category not in {ServiceCategory.NONE, ServiceCategory.OTHER} else 0.0
    budget_bonus = 0.12 if (budget.stated or paid_mention and not unpaid_only) else 0.0
    urgency_obj, urgency_score, urgency_hits = _urgency_for(text, language)
    urgency_bonus = 0.04 if urgency_obj in {Urgency.HIGH, Urgency.MEDIUM} else 0.0

    intent = strong_component + medium_component + service_bonus + budget_bonus + urgency_bonus
    if hard_veto:
        intent -= 0.85
    else:
        intent -= seller_soft_penalty
    intent -= discussion_penalty
    if unpaid_only and not listing:
        intent -= 0.28
    if prohibited_hits:
        intent -= 0.15
    # A pure seller / promo / discussion post must never pass.
    if hard_veto and not strong_hits and not listing:
        intent = min(intent, 0.05)
    if non_buyer_hard and not listing:
        intent = min(intent, 0.2)
    intent = round(max(0.0, min(1.0, intent)), 3)

    # ---------------------------------------------------- publication type
    # Categories are mutually exclusive. Only LeadType.ORDER is a commercial lead.
    if listing:
        commercial_candidate = (
            bool(text) and not hard_veto and not prohibited_hits and not unpaid_only
            and not closed_hits and not vacancy_hits and not spam_hard_hits
        )
    else:
        commercial_candidate = (
            intent >= 0.45
            and not hard_veto
            and not unpaid_only
            and not prohibited_hits
            and not closed_hits
            and not vacancy_hits
            and not collaboration_hits
            and not spam_hits
            and not spam_hard_hits
            and bool(text)
        )

    is_commercial = False
    if closed_hits:
        lead_type = LeadType.CLOSED
    elif spam_hard_hits and not listing:
        lead_type = LeadType.SPAM
    elif collaboration_hits and not listing:
        lead_type = LeadType.COLLABORATION
    elif seller_hard:
        lead_type = LeadType.SELLER_OFFER
    elif non_buyer_hard:
        lead_type = LeadType.AD if _looks_like_promo(non_buyer_hard_hits, text) else LeadType.DISCUSSION
    elif unpaid_only:
        lead_type = LeadType.FREE_HELP
    elif prohibited_hits:
        lead_type = LeadType.SPAM
    elif vacancy_hits:
        lead_type = LeadType.VACANCY
    elif spam_hits and not strong_hits and not listing and intent < 0.7:
        lead_type = LeadType.SPAM
    elif commercial_candidate:
        lead_type = LeadType.ORDER
        is_commercial = True
    elif seller_soft_hits and not strong_hits and not medium_hits and not listing:
        lead_type = LeadType.SELLER_OFFER
    elif educational_hits:
        lead_type = LeadType.EDUCATIONAL
    elif idea_hits:
        lead_type = LeadType.IDEA
    elif discussion_hits or medium_hits or category != ServiceCategory.NONE:
        lead_type = LeadType.DISCUSSION
    else:
        lead_type = LeadType.UNKNOWN

    # Intent = probability-like measure of a commercial order. Non-orders get a
    # type-specific cap so they never inflate "commercial probability" statistics.
    intent_caps = {
        LeadType.VACANCY: 0.35, LeadType.FREE_HELP: 0.15, LeadType.IDEA: 0.30,
        LeadType.AD: 0.20, LeadType.SPAM: 0.08, LeadType.EDUCATIONAL: 0.15,
        LeadType.COLLABORATION: 0.35, LeadType.CLOSED: 0.08, LeadType.DISCUSSION: 0.35,
        LeadType.SELLER_OFFER: 0.12, LeadType.UNKNOWN: 0.30,
    }
    if not is_commercial:
        intent = round(min(intent, intent_caps.get(lead_type, 0.3)), 3)
        # Salaries/gains of non-orders must not masquerade as a stated project budget.
        budget = BudgetInfo()
        paid_signal = False
    else:
        paid_signal = bool(budget.stated or (paid_mention and not unpaid_only) or listing)

    fit_score, fit_flags = _fit_score(
        text,
        category,
        is_seller=seller_hard,
        unpaid=unpaid_only,
        prohibited=bool(prohibited_hits),
        is_order_listing=listing,
        non_it_override=non_it_override,
        non_it_hits=non_it_hits,
        dev_deliverable=dev_deliverable,
    )
    if unpaid_only:
        fit_score = min(fit_score, 0.45)

    specificity = _specificity(text, category, budget.stated)
    complexity = _complexity(text, category)
    revenue = _revenue_estimate(category, complexity, language, budget, is_commercial=is_commercial)
    task_summary = _task_summary(post.title, post.body, category)
    recommended_service = RECOMMENDED_SERVICES.get(category, SERVICE_LABELS[ServiceCategory.OTHER.value])
    if is_commercial and category in {ServiceCategory.NONE, ServiceCategory.OTHER} and fit_score >= 0.35:
        recommended_service = "Разработка под задачу"

    # ------------------------------------------------------------- facts
    facts: list[str] = []
    assumptions: list[str] = []
    red_flags: list[str] = list(fit_flags)
    country = detect_country(text, source=post.source, community=post.community)
    if listing and lead_type == LeadType.ORDER:
        facts.append("Публикация размещена в публичной ленте заказов фриланс-площадки: это предложение заказа, а не обычное обсуждение.")
    elif listing:
        facts.append(f"Публикация размещена в ленте фриланс-площадки, но классифицирована как «{LEAD_TYPE_LABELS[lead_type.value]}», а не коммерческий заказ.")
    if lead_type != LeadType.ORDER:
        facts.append(f"Тип публикации: {LEAD_TYPE_LABELS[lead_type.value]}.")
    if country:
        assumptions.append("Страна/регион определены эвристически по тексту публикации и требуют проверки.")
    if strong_hits:
        facts.append(f"В тексте есть прямой запрос исполнителя (совпадений: {len(strong_hits)}): «{truncate(strong_hits[0], 90)}».")
    elif not is_commercial and not listing:
        facts.append("Прямого запроса исполнителя в тексте не найдено.")
    if category not in {ServiceCategory.NONE, ServiceCategory.OTHER}:
        facts.append(f"Задача относится к категории «{SERVICE_LABELS[category.value]}».")
    if budget.stated:
        cur_note = " (валюта в тексте не указана, предполагается по языку)" if budget_extraction.currency_assumed else ""
        facts.append(f"Заказчик явно указал бюджет: {_format_budget_from(budget)}{cur_note}. Фрагмент: «{truncate(budget.evidence or '', 120)}».")
        if budget_extraction.currency_assumed:
            assumptions.append("Валюта бюджета не указана в тексте и определена по языку публикации.")
        if not is_supported_currency(budget.currency):
            facts.append(
                f"Валюта бюджета {budget.currency or 'не определена'} не поддерживается (только RUB и USD): "
                "заказ не показывается в основных списках, пересчёт не выполняется."
            )
    elif is_commercial and (paid_mention or listing):
        facts.append("Прямая сумма бюджета не указана, но есть признаки оплаты (площадка заказов или готовность платить).")
    elif is_commercial:
        facts.append("Сумма бюджета в публикации не указана.")
        assumptions.append("Возможность и размер оплаты не подтверждены — уточните бюджет до начала работы.")
    if urgency_hits:
        facts.append(f"Срочность: {urgency_obj.value}. Фрагмент: «{truncate(urgency_hits[0], 80)}».")
    if listing and not budget.stated:
        facts.append("Бюджет в ленте не раскрыт; сумма станет известна из заявки/ставок на площадке.")
    if contact.methods:
        facts.append(f"Доступный публичный способ связи: {contact.primary_method}.")
    else:
        facts.append("Прямого публичного контакта нет — доступен ответ в исходном обсуждении.")
    if seller_hard_hits:
        facts.append("Найдены явные признаки предложения услуг (исполнитель, а не заказчик).")
    if non_buyer_hard_hits:
        facts.append("Найдены признаки рекламной статьи, гида или обсуждения (не запрос заказчика).")
    if seller_soft_hits and not hard_veto:
        facts.append("Есть отдельные признаки самопрезентации исполнителя; они учтены со снижением оценки.")
    if unpaid_hits:
        facts.append(f"Упомянута неоплачиваемая основа: «{truncate(unpaid_hits[0], 80)}».")
    if prohibited_hits:
        facts.append("Найдены признаки задачи, которую не следует выполнять (обход защит/накрутка/взлом/сомнительные данные).")

    if revenue.min is not None and revenue.max is not None:
        assumptions.append(
            f"Потенциальный доход {_format_budget_from(RevenueEstimate(min=revenue.min, max=revenue.max, currency=revenue.currency))} — {revenue.rationale}"
        )
    if is_commercial and not budget.stated:
        assumptions.append("Сроки, итоговая сложность и готовность заказчика платить требуют уточнения в переписке.")
    if is_commercial and budget.stated:
        assumptions.append("Указанный бюджет — заявленный заказчиком, а не гарантированная оплата.")
    type_reasons = {
        LeadType.VACANCY: "это вакансия / наём в штат, а не заказ на услугу",
        LeadType.FREE_HELP: "просьба о бесплатной помощи",
        LeadType.IDEA: "обсуждение идеи, а не запрос исполнителя",
        LeadType.EDUCATIONAL: "учебный вопрос",
        LeadType.COLLABORATION: "предложение сотрудничества/партнёрства, а не заказ",
        LeadType.CLOSED: "заказ уже закрыт или исполнитель найден",
        LeadType.SPAM: "спам или недопустимая задача",
    }
    if not is_commercial:
        reasons = []
        if lead_type in type_reasons:
            reasons.append(type_reasons[lead_type])
        if seller_hard_hits and lead_type == LeadType.SELLER_OFFER:
            reasons.append("публикация предлагает услуги, а не ищет исполнителя")
        if non_buyer_hard_hits and lead_type == LeadType.AD:
            reasons.append("это рекламная статья, гид или рекламное объявление, а не запрос заказчика")
        if non_buyer_hard_hits and lead_type == LeadType.DISCUSSION:
            reasons.append("это обсуждение/вопрос, а не коммерческий запрос")
        if unpaid_only and lead_type == LeadType.FREE_HELP and "бесплатной" not in "; ".join(reasons):
            reasons.append("работа предлагается на неоплачиваемой основе")
        if discussion_hits and not non_buyer_hard and lead_type not in {LeadType.IDEA, LeadType.EDUCATIONAL}:
            reasons.append("это обсуждение/вопрос, а не коммерческий запрос")
        if prohibited_hits and lead_type == LeadType.SPAM and "недопустимая" not in "; ".join(reasons):
            reasons.append("задача выглядит недопустимой")
        if not reasons:
            reasons.append("недостаточно признаков коммерческого запроса")
        if not contact.methods:
            red_flags.append("Нет прямого контакта.")
        if seller_hard_hits:
            red_flags.append("Автор предлагает услуги (For Hire / исполнитель), а не покупает их.")
        if non_buyer_hard_hits:
            red_flags.append("Контентная статья / реклама / обсуждение, а не запрос исполнителя.")
        if unpaid_only:
            red_flags.append("Неоплачиваемая основа.")
        reasoning = "Публикация не признана коммерческим запросом: " + "; ".join(reasons) + "."
    else:
        parts = []
        if strong_hits:
            parts.append(f"прямой запрос исполнителя ({len(strong_hits)} совпад.)")
        elif listing:
            parts.append("публичный заказ на фриланс-площадке")
        if medium_hits and not strong_hits:
            parts.append("контекстные признаки поиска решения")
        parts.append(f"категория «{SERVICE_LABELS[category.value]}»")
        if budget.stated:
            parts.append("бюджет указан явно")
        elif paid_mention or listing:
            parts.append("есть признаки оплаты без точной суммы")
        if urgency_obj == Urgency.HIGH:
            parts.append("высокая срочность")
        if seller_soft_hits:
            parts.append("учтены слабые признаки самопрезентации исполнителя")
        reasoning = "Коммерческий запрос: " + ", ".join(parts) + "."
    if fit_flags:
        red_flags.extend(f for f in fit_flags if f not in red_flags)

    confidence = 0.6
    if listing:
        confidence += 0.15
    if strong_hits:
        confidence += min(0.15, 0.05 * len(strong_hits))
    if seller_hard_hits:
        confidence += 0.12
    if budget.stated:
        confidence += 0.04
    if not text:
        confidence = 0.2
    confidence = round(max(0.2, min(0.92, confidence)), 3)

    llm_candidate = bool(
        text
        and len(text) >= 50
        and lead_type not in {
            LeadType.AD, LeadType.SPAM, LeadType.FREE_HELP, LeadType.SELLER_OFFER,
            LeadType.CLOSED, LeadType.VACANCY, LeadType.COLLABORATION,
        }
        and not hard_veto
        and not prohibited_hits
        and not unpaid_only
        and not non_it_override
        and (intent >= 0.17 or category != ServiceCategory.NONE or listing)
    )

    specialist = extract_specialist(text)
    deadline = extract_deadline(text)
    requirements = extract_requirements(text)
    if specialist:
        facts.append(f"Требуется специалист: {specialist}.")
    if deadline:
        facts.append(f"Срок выполнения: {deadline}.")

    return LeadAnalysis(
        is_commercial_request=is_commercial,
        lead_type=lead_type,
        direct_contact=direct_contact,
        country=country,
        intent_score=intent,
        specificity_score=specificity,
        service_category=category,
        service_label=SERVICE_LABELS[category.value],
        task_summary=task_summary,
        specialist=specialist,
        deadline=deadline,
        requirements=requirements,
        budget=budget,
        paid_signal=paid_signal,
        urgency=urgency_obj,
        urgency_score=urgency_score,
        complexity=complexity,
        feasibility_score=fit_score,
        estimated_revenue=revenue,
        recommended_service=recommended_service,
        language=language,
        facts=facts,
        assumptions=assumptions,
        red_flags=red_flags,
        reasoning=reasoning,
        analyzer="heuristics",
        confidence=confidence,
        llm_candidate=llm_candidate,
    )


def estimate_revenue(
    category: ServiceCategory,
    complexity: Complexity,
    language: str,
    budget: BudgetInfo,
    *,
    is_commercial: bool,
) -> RevenueEstimate:
    """Public wrapper used by the LLM merge step."""
    return _revenue_estimate(category, complexity, language, budget, is_commercial=is_commercial)


def _format_budget_from(budget: BudgetInfo | RevenueEstimate) -> str:
    from ..utils import format_budget

    return format_budget(budget.min, budget.max, budget.currency)
