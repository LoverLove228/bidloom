"""Personalized reply generation (Qwen when enabled, safe template fallback).

Messages are drafts only. Bidloom never sends them automatically.
"""

from __future__ import annotations

import logging
import re

from ..config import Settings
from ..models import LeadAnalysis, RawPost, ReplyStyle, ServiceCategory
from ..utils import normalize_text, strip_urls, truncate
from .prompts import build_reply_messages
from .qwen import QwenClient, QwenError

logger = logging.getLogger(__name__)

_TOPIC_RE = re.compile(r"^\s*(?:\[[^\]]+\]\s*)+")

SOLUTIONS_RU: dict[ServiceCategory, str] = {
    ServiceCategory.TELEGRAM_BOT: (
        "Могу собрать Telegram-бота под ваш сценарий: продумать структуру диалога, подключить нужные API и платежи при необходимости, "
        "настроить хранение заявок и админку для контроля."
    ),
    ServiceCategory.AI_AGENT: (
        "Могу сделать AI-агента: связать модель с вашими данными и инструментами, продумать сценарии запросов, ограничения и логирование результатов."
    ),
    ServiceCategory.AUTOMATION: (
        "Могу автоматизировать этот процесс: разобрать шаги, настроить передачу данных между сервисами и добавить уведомления, "
        "чтобы ручная работа ушла."
    ),
    ServiceCategory.PYTHON: (
        "Могу написать Python-решение под эту задачу: разбить логику на модули, добавить обработку ошибок и понятный способ запуска."
    ),
    ServiceCategory.WEB: (
        "Могу сделать нужный веб-интерфейс: продумать структуру, сверстать адаптивные страницы и подключить необходимую логику."
    ),
    ServiceCategory.SAAS: (
        "Могу собрать MVP: определить минимальный набор функций, сделать рабочий прототип и заложить основу для дальнейшего развития."
    ),
    ServiceCategory.DOCS: (
        "Могу настроить обработку документов: извлечение данных, приведение к нужному формату и автоматическое формирование итоговых файлов."
    ),
    ServiceCategory.API: (
        "Могу выполнить интеграцию: изучить документацию API, настроить обмен данными, обработку ошибок и повторные попытки при сбоях."
    ),
    ServiceCategory.TABLES: (
        "Могу автоматизировать работу с таблицами: настроить сбор и обновление данных, нужные формулы и отчёты без ручного переноса."
    ),
    ServiceCategory.OTHER: (
        "Могу взять эту задачу в работу: сначала уточню детали, затем предложу понятный план реализации по этапам."
    ),
    ServiceCategory.NONE: (
        "Могу взять эту задачу в работу: сначала уточню детали, затем предложу понятный план реализации по этапам."
    ),
}

QUESTIONS_RU: dict[ServiceCategory, str] = {
    ServiceCategory.TELEGRAM_BOT: "какой основной сценарий бота и откуда он должен получать данные",
    ServiceCategory.AI_AGENT: "какие данные и сервисы должен использовать агент и где хранить историю обращений",
    ServiceCategory.AUTOMATION: "какие сервисы участвуют в процессе и по какому событию всё должно запускаться",
    ServiceCategory.PYTHON: "какие входные и выходные данные у задачи и где скрипт будет запускаться",
    ServiceCategory.WEB: "сколько страниц или экранов нужно и есть ли готовый макет либо примеры",
    ServiceCategory.SAAS: "какие 3–5 функций обязательны для первой версии и кто будет пользователем",
    ServiceCategory.DOCS: "какие документы на входе, что из них нужно извлекать и в каком формате получать результат",
    ServiceCategory.API: "с какими сервисами нужна интеграция и есть ли доступ к документации или тестовым ключам",
    ServiceCategory.TABLES: "какие данные и откуда попадают в таблицу и какой результат нужен на выходе",
    ServiceCategory.OTHER: "какой результат считается готовым и есть ли примеры или черновое ТЗ",
    ServiceCategory.NONE: "какой результат считается готовым и есть ли примеры или черновое ТЗ",
}

SOLUTIONS_EN: dict[ServiceCategory, str] = {
    ServiceCategory.TELEGRAM_BOT: (
        "I can build the Telegram bot around your workflow: design the conversation flow, connect the required APIs and payments if needed, "
        "and set up request storage plus an admin view for control."
    ),
    ServiceCategory.AI_AGENT: (
        "I can build an AI agent that connects the model to your data and tools, with clear interaction scenarios, guardrails, and result logging."
    ),
    ServiceCategory.AUTOMATION: (
        "I can automate this workflow by mapping the steps, wiring data transfer between the services, and adding notifications so manual work is no longer needed."
    ),
    ServiceCategory.PYTHON: (
        "I can write a Python solution for this task, split into clear modules with error handling and a straightforward way to run it."
    ),
    ServiceCategory.WEB: (
        "I can build the web interface: structure the pages, implement a responsive layout, and connect the required logic."
    ),
    ServiceCategory.SAAS: (
        "I can build the MVP by narrowing it to the essential features, delivering a working prototype, and keeping the foundation ready for further growth."
    ),
    ServiceCategory.DOCS: (
        "I can set up document processing: extracting the data, normalizing it into the required format, and generating the final files automatically."
    ),
    ServiceCategory.API: (
        "I can handle the integration: review the API documentation, set up the data exchange, and add error handling and retries for failures."
    ),
    ServiceCategory.TABLES: (
        "I can automate the spreadsheet workflow: set up data collection and refresh, the needed formulas, and reports without manual copying."
    ),
    ServiceCategory.OTHER: (
        "I can take this task on: first I would clarify the details, then suggest a clear step-by-step implementation plan."
    ),
    ServiceCategory.NONE: (
        "I can take this task on: first I would clarify the details, then suggest a clear step-by-step implementation plan."
    ),
}

QUESTIONS_EN: dict[ServiceCategory, str] = {
    ServiceCategory.TELEGRAM_BOT: "what the bot's main scenario is and where it should get its data",
    ServiceCategory.AI_AGENT: "which data sources and tools the agent should use and where the conversation history should live",
    ServiceCategory.AUTOMATION: "which services are involved and what event should trigger the workflow",
    ServiceCategory.PYTHON: "what the input and output data look like and where the script will run",
    ServiceCategory.WEB: "how many pages or screens you need and whether there is an existing mockup or reference",
    ServiceCategory.SAAS: "which 3–5 features are essential for the first version and who the main users are",
    ServiceCategory.DOCS: "what documents go in, what data should be extracted, and in what format you need the output",
    ServiceCategory.API: "which services need to be integrated and whether you have API docs or test credentials",
    ServiceCategory.TABLES: "where the data comes from, how it enters the sheet, and what the final output should look like",
    ServiceCategory.OTHER: "what the finished result should look like and whether you have examples or a draft spec",
    ServiceCategory.NONE: "what the finished result should look like and whether you have examples or a draft spec",
}

_FORBIDDEN_CLAIMS = re.compile(
    r"(?:\b\d+\+?\s*years?\s+of\s+experience\b|\bmy\s+portfolio\b|\bmy\s+past\s+clients\b|"
    r"\bмо[йи]\s+портфолио\b|\bмои\s+клиенты\b|\bмои\s+проекты\b|\b\d+\+?\s+лет\s+опыта\b|"
    r"\[[A-Za-zА-Яа-яЁё ]{2,20}\])",
    re.IGNORECASE,
)


class ReplyGenerator:
    def __init__(self, settings: Settings, client: QwenClient | None = None):
        self.settings = settings
        self.client = client or QwenClient.from_settings(settings)
        self.last_error: str | None = None

    # ------------------------------------------------------------ identity
    def identity_parts(self) -> list[str]:
        parts: list[str] = []
        if self.settings.user_display_name.strip():
            parts.append(self.settings.user_display_name.strip())
        tg = self.settings.user_telegram.strip()
        if tg:
            parts.append(tg if tg.startswith("@") else f"@{tg}")
        if self.settings.user_email.strip():
            parts.append(self.settings.user_email.strip())
        if self.settings.user_portfolio_url.strip():
            parts.append(self.settings.user_portfolio_url.strip())
        return parts

    def identity_text(self) -> str:
        return ", ".join(self.identity_parts())

    def _signature(self) -> str:
        parts = self.identity_parts()
        if not parts:
            return ""
        return "\n\n— " + ", ".join(parts)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _topic(post: RawPost, analysis: LeadAnalysis) -> str:
        raw = analysis.task_summary.strip() or post.title.strip() or post.body.strip()
        raw = normalize_text(strip_urls(raw))
        raw = re.sub(r"[#*_`>]+", " ", raw)
        raw = _TOPIC_RE.sub("", raw)
        raw = re.sub(r"\s+", " ", raw).strip(" «»\"'—-")
        raw = raw.replace("«", "“").replace("»", "”")
        if len(raw) > 170:
            raw = truncate(raw, 170)
        return raw or "вашей задаче"

    # -------------------------------------------------------------- templates
    @staticmethod
    def _first_sentence(text: str) -> str:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
        return parts[0] if parts else text.strip()

    def _template_style(self, post: RawPost, analysis: LeadAnalysis, language: str, style: str) -> str:
        category = analysis.service_category
        topic = self._topic(post, analysis)
        signature = self._signature()
        has_topic = bool(topic and topic != "вашей задаче")
        style = style if style in {s.value for s in ReplyStyle} else ReplyStyle.DETAILED.value

        if language == "ru":
            solution = SOLUTIONS_RU.get(category, SOLUTIONS_RU[ServiceCategory.OTHER])
            question = QUESTIONS_RU.get(category, QUESTIONS_RU[ServiceCategory.OTHER])
            if style == ReplyStyle.SHORT.value:
                lines = [
                    "Здравствуйте! Увидел вашу задачу" + (f": «{topic}»." if has_topic else "и хочу откликнуться."),
                    self._first_sentence(solution),
                    f"Уточните, пожалуйста, {question}.",
                ]
                return " ".join(lines) + signature
            if style == ReplyStyle.BUSINESS.value:
                lines = [
                    "Здравствуйте! По вашей задаче" + (f" «{topic}»." if has_topic else "."),
                    "Предлагаю следующий подход: " + solution,
                    f"Для оценки объёма и сроков мне нужно уточнить: {question}.",
                ]
                if analysis.urgency.value == "high":
                    lines.append("С учётом срочности готов приступить к первому этапу сразу после согласования деталей.")
                if not analysis.budget.stated:
                    lines.append("Подскажите, пожалуйста, ориентир по бюджету и желаемым срокам.")
                return " ".join(lines) + signature
            if style == ReplyStyle.FRIENDLY.value:
                lines = [
                    "Здравствуйте! Зацепила ваша задача" + (f": «{topic}»." if has_topic else "."),
                    solution,
                    f"Чтобы не гадать со сроками, подскажите, пожалуйста, {question}.",
                ]
                if analysis.urgency.value == "high":
                    lines.append("Вижу, что вопрос срочный — могу начать с первого шага сразу после уточнения деталей.")
                if not analysis.budget.stated:
                    lines.append("И сориентируйте, пожалуйста, по бюджету — так проще предложить оптимальный вариант.")
                return " ".join(lines) + signature
            # detailed (default)
            topic_text = f"«{topic}»" if has_topic else "на вашу публикацию"
            lines = [
                f"Здравствуйте! Откликаюсь {('на задачу ' + topic_text) if has_topic else topic_text}.",
                solution,
                f"Чтобы точно оценить объём и сроки, уточните, пожалуйста, {question}.",
            ]
            if analysis.urgency.value == "high":
                lines.append("С учётом срочности могу начать с первого шага сразу после уточнения деталей.")
            if not analysis.budget.stated:
                lines.append("Подскажите, пожалуйста, есть ли ориентир по бюджету.")
            return " ".join(lines) + signature

        # English styles
        solution = SOLUTIONS_EN.get(category, SOLUTIONS_EN[ServiceCategory.OTHER])
        question = QUESTIONS_EN.get(category, QUESTIONS_EN[ServiceCategory.OTHER])
        if style == ReplyStyle.SHORT.value:
            intro = f"Hi! I saw your task: “{topic}”." if has_topic else "Hi! I saw your post and wanted to reach out."
            lines = [intro, self._first_sentence(solution), f"Could you clarify {question}?"]
            return " ".join(lines) + signature
        if style == ReplyStyle.BUSINESS.value:
            intro = f"Hello! Regarding your request: “{topic}”." if has_topic else "Hello! Regarding your request:"
            lines = [
                intro,
                "Proposed approach: " + solution,
                f"To estimate the scope and timeline, I would need to clarify {question}.",
            ]
            if analysis.urgency.value == "high":
                lines.append("Given the urgency, I can start on the first step as soon as the details are aligned.")
            if not analysis.budget.stated:
                lines.append("Could you also share your target budget and preferred timeline?")
            return " ".join(lines) + signature
        if style == ReplyStyle.FRIENDLY.value:
            intro = f"Hi! Your task caught my attention: “{topic}”." if has_topic else "Hi! Your post caught my attention."
            lines = [intro, solution, f"So I don’t guess on timelines — could you clarify {question}?"]
            if analysis.urgency.value == "high":
                lines.append("I can see it’s urgent, so I can start with the first step as soon as the details are clear.")
            if not analysis.budget.stated:
                lines.append("And do you have a rough budget in mind? That helps me suggest the best option.")
            return " ".join(lines) + signature
        intro = f"Hi! I saw your post about this task: “{topic}”." if has_topic else "Hi! I saw your post and wanted to reach out about the task."
        lines = [intro, solution, f"To estimate the scope and timeline, could you clarify {question}?"]
        if analysis.urgency.value == "high":
            lines.append("Given the urgency, I can start with the first step as soon as the details are clear.")
        if not analysis.budget.stated:
            lines.append("Also, do you have a target budget in mind?")
        return " ".join(lines) + signature

    def _template(self, post: RawPost, analysis: LeadAnalysis, language: str) -> str:
        return self._template_style(post, analysis, language, ReplyStyle.DETAILED.value)

    # ------------------------------------------------------------------ LLM
    def _llm_reply(self, post: RawPost, analysis: LeadAnalysis, language: str, style: str = "detailed") -> str:
        messages = build_reply_messages(
            language=language,
            title=post.title,
            text=post.full_text,
            task_summary=analysis.task_summary,
            service_label=analysis.recommended_service or analysis.service_label,
            budget_stated=analysis.budget.stated,
            urgency=analysis.urgency.value,
            identity=self.identity_text(),
            style=style,
        )
        raw = self.client.chat(messages, max_tokens=500, temperature=0.55)
        text = raw.strip()
        text = re.sub(r"^```(?:[a-zA-Z]+)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
        text = re.sub(r"^(?:Тема|Subject)\s*:\s*.*\n+", "", text, flags=re.IGNORECASE).strip()
        if len(text) >= 2 and text[0] in {'"', "«", "“"} and text[-1] in {'"', "»", "”"}:
            text = text[1:-1].strip()
        if len(text) < 45:
            raise QwenError("LLM вернула слишком короткий ответ.")
        if len(text) > 2000:
            text = truncate(text, 2000)
        if _FORBIDDEN_CLAIMS.search(text):
            raise QwenError("LLM добавила неподтверждённые заявления об опыте или placeholder; использован шаблон.")
        return text

    # --------------------------------------------------------------- public
    def generate(
        self,
        post: RawPost,
        analysis: LeadAnalysis,
        *,
        use_llm: bool = True,
        style: str = ReplyStyle.DETAILED.value,
    ) -> tuple[str, str]:
        """Return (body, generator_name) for one style. Never sends anything."""
        if not analysis.is_commercial_request:
            return "", "skipped"
        language = "ru" if (analysis.language or "").lower().startswith("ru") else "en"
        self.last_error = None
        if use_llm and post.allow_external_ai and self.client.is_available:
            try:
                body = self._llm_reply(post, analysis, language, style=style)
                return body, f"qwen:{self.client.model}"
            except QwenError as exc:
                self.last_error = truncate(str(exc), 300)
                logger.warning("Qwen reply failed, using template fallback: %s", self.last_error)
        return self._template_style(post, analysis, language, style), "template"

    def generate_variants(
        self,
        post: RawPost,
        analysis: LeadAnalysis,
        *,
        use_llm: bool = True,
        styles: list[str] | None = None,
    ) -> dict[str, tuple[str, str]]:
        """Generate short/detailed/business/friendly variants.

        Qwen (when enabled) is used for at most ONE style per call (detailed by
        default) to keep the per-run call budget small; the other styles are
        generated by safe local templates and can be regenerated individually.
        """
        if not analysis.is_commercial_request:
            return {}
        styles = styles or [s.value for s in ReplyStyle]
        llm_style = ReplyStyle.DETAILED.value if ReplyStyle.DETAILED.value in styles else styles[0]
        language = "ru" if (analysis.language or "").lower().startswith("ru") else "en"
        results: dict[str, tuple[str, str]] = {}
        for style in styles:
            if style == llm_style and use_llm and post.allow_external_ai and self.client.is_available:
                try:
                    body = self._llm_reply(post, analysis, language, style=style)
                    results[style] = (body, f"qwen:{self.client.model}")
                    continue
                except QwenError as exc:
                    self.last_error = truncate(str(exc), 300)
                    logger.warning("Qwen reply failed, using template fallback: %s", self.last_error)
            results[style] = (self._template_style(post, analysis, language, style), "template")
        return results
